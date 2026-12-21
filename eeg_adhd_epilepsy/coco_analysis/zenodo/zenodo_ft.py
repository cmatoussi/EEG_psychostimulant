"""LP-FT of the non-braindecode FMs (MOIRAI / NeuroLM / UBM) on the Zenodo
cohort.

Mirrors zenodo_models.py --mode ft exactly: StratifiedGroupKFold(5, seed 42)
grouped by subject on all pooled resting epochs, torch seed 42+fold,
subject-pooled scoring per fold and per condition from the OOF predictions,
ft_{model}.json in the schema zenodo_leaderboard.py globs.

Training goes through the home LoRA drivers (manual LoRA r8/a16/d0.05, LP-FT
phases, class-weighted loss -- the shared loop in finetune_tslm_lora.
fit_predict_net). MOIRAI/NeuroLM consume raw epochs (n,10,2000) directly
(MOIRAI's packing is channel-count-agnostic; NeuroLM gets the zenodo mapping
via ch_names); UBM consumes official-processor windows built per subject by
extract_ubm_embeddings.subject_windows (concatenated pseudo-raw, one 8-s
window per epoch, <40 s recordings tiled).

Envs: same as zenodo_extract.py (one model per job).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/mat/projects/EEG_psychostimulant/eeg_adhd_epilepsy/coco_analysis")
sys.path.insert(0, str(Path(__file__).parent))

from zenodo_models import pool_scores  # noqa: E402
from zenodo_extract import load_epochs, D, RES  # noqa: E402


def main():
    import torch
    from sklearn.model_selection import StratifiedGroupKFold

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["moirai", "neurolm", "ubm"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--smoke", action="store_true", help="16-subject crash check")
    args = ap.parse_args()

    X, y, subj, cond, ch10 = load_epochs(args.smoke)
    print(f"[{args.model}-ft] zenodo data {X.shape} ch={ch10} "
          f"subjects={len(np.unique(subj))}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.model == "ubm":
        import mne
        import extract_ubm_embeddings as ex
        from finetune_tslm_lora import LORA
        from finetune_ubm_lora import train_eval as ubm_train_eval
        from universal_brain import load_processor
        proc = load_processor("base", device="eeg")
        montage = mne.channels.make_standard_montage("standard_1020")
        Xw = np.zeros((len(X), len(ch10), 1600), np.float32)
        pos = None
        for s in np.unique(subj):
            m = subj == s
            inputs = ex.subject_windows(proc, X[m], ch10, montage)
            Xw[m] = inputs["x"].numpy().astype(np.float32)
            if pos is None:
                pos = inputs["channel_positions"][0].numpy().astype(np.float32)
        print(f"[ubm-ft] windows {Xw.shape}", flush=True)

        def fit(tr, te, kw):
            return ubm_train_eval(dict(LORA), "lp_ft", pos, Xw[tr], y[tr],
                                  Xw[te], dev, batch=args.batch, **kw)
    else:
        from finetune_tslm_lora import LORA, train_eval as tslm_train_eval
        X = X.astype(np.float32)
        ch_names = ch10 if args.model == "neurolm" else None

        def fit(tr, te, kw):
            return tslm_train_eval(args.model, dict(LORA), "lp_ft", X[tr],
                                   y[tr], X[te], dev, batch=args.batch,
                                   ch_names=ch_names, **kw)

    n_splits = 2 if args.smoke else 5
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    folds = []
    oof = np.full(len(y), np.nan)
    for k, (tr, te) in enumerate(skf.split(X, y, subj)):
        torch.manual_seed(42 + k)
        prob = fit(tr, te, {"max_epochs": 2} if args.smoke else {})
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
