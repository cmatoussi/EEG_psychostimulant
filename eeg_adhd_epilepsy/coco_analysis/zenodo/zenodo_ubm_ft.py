"""UBM LP-FT on the Zenodo cohort.

Mirrors zenodo_models.py --mode ft exactly (StratifiedGroupKFold(5, seed 42)
grouped by subject on all pooled resting epochs, torch seed 42+fold,
subject-pooled scoring per fold and per condition from the OOF predictions,
ft_ubm.json in the schema zenodo_leaderboard.py globs) but trains through
finetune_ubm_lora.train_eval (manual LoRA r8/a16/d0.05, LP-FT phases,
class-weighted loss) on the official-processor windows built the same way as
zenodo_ubm_extract.py (per-subject concatenated pseudo-raw, 10-channel
montage, one 8-s window per epoch, <40 s recordings tiled).

Env: ep_ubm venv + arrow module, offline HF cache (see zenodo_ubm_extract.py).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/mat/projects/EEG_psychostimulant/eeg_adhd_epilepsy/coco_analysis")
sys.path.insert(0, str(Path(__file__).parent))

from zenodo_models import pool_scores  # noqa: E402

D = Path("/home/mat/scratch/results/zenodo_dataset")
RES = D / "results"


def build_windows(X, subj):
    """Zenodo epochs (n,10,2000) -> UBM processor windows (n,10,1600) + positions."""
    import mne
    from universal_brain import load_processor
    z = np.load(D / "data/epochs.npz", allow_pickle=True)
    ch10 = [str(c) for c in z["ch_names"]]
    proc = load_processor("base", device="eeg")
    montage = mne.channels.make_standard_montage("standard_1020")
    Xw = np.zeros((len(X), len(ch10), 1600), np.float32)
    pos = None
    for s in np.unique(subj):
        m = subj == s
        cont = np.concatenate(list(X[m].astype(np.float64)), axis=1)
        min_len = int(40.0 * 200.0)
        if cont.shape[1] < min_len:
            cont = np.tile(cont, int(np.ceil(min_len / cont.shape[1])))
        info = mne.create_info(ch10, 200.0, "eeg")
        raw = mne.io.RawArray(cont, info, verbose="ERROR")
        raw.set_montage(montage, match_case=False)
        starts = [10.0 * k for k in range(int(m.sum()))]
        inputs = proc(raw, starts=starts, duration=8.0)
        Xw[m] = inputs["x"].numpy().astype(np.float32)
        if pos is None:
            pos = inputs["channel_positions"][0].numpy().astype(np.float32)
    return Xw, pos


def main():
    import torch
    from sklearn.model_selection import StratifiedGroupKFold
    from finetune_tslm_lora import LORA
    from finetune_ubm_lora import train_eval

    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--smoke", action="store_true", help="16-subject crash check")
    args = ap.parse_args()

    z = np.load(D / "data/epochs.npz", allow_pickle=True)
    X = z["X"]
    y = z["y"].astype(int)
    subj = z["subject"].astype(str)
    cond = z["condition"].astype(str)
    if args.smoke:
        keep = np.isin(subj, np.unique(subj)[:16])
        X, y, subj, cond = X[keep], y[keep], subj[keep], cond[keep]
    print(f"[ubm-ft] zenodo data {X.shape} subjects={len(np.unique(subj))}",
          flush=True)

    Xw, pos = build_windows(X, subj)
    print(f"[ubm-ft] windows {Xw.shape}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = dict(LORA)
    n_splits = 2 if args.smoke else 5
    max_epochs = 2 if args.smoke else None
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    folds = []
    oof = np.full(len(y), np.nan)
    for k, (tr, te) in enumerate(skf.split(Xw, y, subj)):
        torch.manual_seed(42 + k)
        kw = {} if max_epochs is None else {"max_epochs": max_epochs}
        prob = train_eval(cfg, "lp_ft", pos, Xw[tr], y[tr], Xw[te], dev,
                          batch=args.batch, **kw)
        oof[te] = prob
        sc = pool_scores(prob, y[te], subj[te])
        folds.append(sc)
        print(f"  fold {k}: {sc}", flush=True)
        if dev == "cuda":
            torch.cuda.empty_cache()

    out = {"model": "ubm", "mode": "lp_ft", "folds": folds}
    for tag, m in (("all", ~np.isnan(oof)),
                   ("EC", (cond == "EC") & ~np.isnan(oof)),
                   ("EO", (cond == "EO") & ~np.isnan(oof))):
        out[tag] = pool_scores(oof[m], y[m], subj[m])
        print(f"  {tag}: {out[tag]}", flush=True)
    if not args.smoke:
        (RES / "ft_ubm.json").write_text(json.dumps(out, indent=2))
        print("--> wrote ft_ubm.json", flush=True)


if __name__ == "__main__":
    main()
