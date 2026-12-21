"""MOIRAI / NeuroLM LP-FT on the Zenodo cohort.

Mirrors zenodo_models.py --mode ft and zenodo_ubm_ft.py: grouped 5-fold CV
(StratifiedGroupKFold, seed 42) on all pooled resting epochs, torch seed
42+fold, subject-pooled scoring per fold and per condition from the OOF
predictions, ft_{model}.json in the schema zenodo_leaderboard.py globs.
Training goes through finetune_tslm_lora.train_eval (manual LoRA r8/a16/d0.05,
LP-FT phases, class-weighted loss); both wrappers consume raw epochs
(n, 10, 2000) directly -- MOIRAI's packing is channel-count-agnostic and
NeuroLM receives the zenodo 10-channel mapping via ch_names.

Env (same as the home TSLM fine-tunes; array runner activates /home/mat/ep):
  PYTHONPATH=coco-pipe:uni2ts/src:~/.local/... (moirai shims)
  HF_HOME=hf_cache offline; NeuroLM repo on path via the driver.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/mat/projects/EEG_psychostimulant/eeg_adhd_epilepsy/coco_analysis")
sys.path.insert(0, str(Path(__file__).parent))

from zenodo_models import pool_scores  # noqa: E402

D = Path("/home/mat/scratch/results/zenodo_dataset")
RES = D / "results"


def main():
    import torch
    from sklearn.model_selection import StratifiedGroupKFold
    from finetune_tslm_lora import LORA, train_eval

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["moirai", "neurolm"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--smoke", action="store_true", help="16-subject crash check")
    args = ap.parse_args()

    z = np.load(D / "data/epochs.npz", allow_pickle=True)
    X = z["X"].astype(np.float32)
    y = z["y"].astype(int)
    subj = z["subject"].astype(str)
    cond = z["condition"].astype(str)
    ch10 = [str(c) for c in z["ch_names"]]
    if args.smoke:
        keep = np.isin(subj, np.unique(subj)[:16])
        X, y, subj, cond = X[keep], y[keep], subj[keep], cond[keep]
    print(f"[{args.model}-ft] zenodo data {X.shape} ch={ch10} "
          f"subjects={len(np.unique(subj))}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = dict(LORA)
    n_splits = 2 if args.smoke else 5
    ch_names = ch10 if args.model == "neurolm" else None
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    folds = []
    oof = np.full(len(y), np.nan)
    for k, (tr, te) in enumerate(skf.split(X, y, subj)):
        torch.manual_seed(42 + k)
        kw = {"max_epochs": 2} if args.smoke else {}
        prob = train_eval(args.model, cfg, "lp_ft", X[tr], y[tr], X[te], dev,
                          batch=args.batch, ch_names=ch_names, **kw)
        oof[te] = prob
        sc = pool_scores(prob, y[te], subj[te])
        folds.append(sc)
        print(f"  fold {k}: {sc}", flush=True)
        if dev == "cuda":
            torch.cuda.empty_cache()

    out = {"model": args.model, "mode": "lp_ft", "folds": folds}
    for tag, m in (("all", ~np.isnan(oof)),
                   ("EC", (cond == "EC") & ~np.isnan(oof)),
                   ("EO", (cond == "EO") & ~np.isnan(oof))):
        out[tag] = pool_scores(oof[m], y[m], subj[m])
        print(f"  {tag}: {out[tag]}", flush=True)
    if not args.smoke:
        (RES / f"ft_{args.model}.json").write_text(json.dumps(out, indent=2))
        print(f"--> wrote ft_{args.model}.json", flush=True)


if __name__ == "__main__":
    main()
