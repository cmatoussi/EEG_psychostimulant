"""Adversarial controls for the scratch-CNN result (shallow).

--control shuffle      : permute epilepsy labels ACROSS SUBJECTS (class counts
                         preserved, every epoch inherits its subject's permuted
                         label) and train exactly as the real run. Any hidden
                         train/test leak keeps performance above chance; a clean
                         pipeline lands at ~0.50.
--control within_adhd  : restrict to recordings from the adhd source study
                         (cases and controls from the same referral stream), so
                         a model cannot score by detecting the source site.

Usage:
    python scratch_controls.py --model shallow --condition EC_baseline \
        --control shuffle --seed 0 --out-dir .../cnn_controls
"""
from __future__ import annotations
import os, argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("COCO_PIPE_PATH", "/home/mat/projects/coco-pipe"))
sys.path.insert(0, str(Path(__file__).parent))
import run_analysis as ra  # noqa: E402
import run_train_scratch as rts  # noqa: E402
import ft_cv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="shallow", choices=["shallow", "eegnet"])
    ap.add_argument("--condition", required=True)
    ap.add_argument("--control", required=True, choices=["shuffle", "within_adhd"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label-csv", default=None)
    args = ap.parse_args()
    args.label_csv = ra.resolve_label_csv(args.condition, args.label_csv)
    cshort = args.condition.replace("_baseline", "")

    config = {"paths": {"data_root": "/home/mat/projects/rrg-kjerbi/shared/eeg-adhdh-epilepsy/"
                        "BIDS/derivatives/preproc/"},
              "signal": {"sfreq": 200.0, "conditions": [args.condition], "epoch_desc": "base",
                         "ch_names": ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3",
                                      "Cz", "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]}}
    label_df = ra.normalize_label_df(pd.read_csv(args.label_csv))

    if args.control == "within_adhd":
        n0 = len(label_df)
        label_df = label_df[label_df["source_dataset"].astype(str) == "adhd"].copy()
        print(f"[within_adhd] {n0} -> {len(label_df)} subjects "
              f"(epilepsy={int(label_df['epilepsy'].sum())})", flush=True)

    X, y, groups = ra.load_eeg_epochs(config, label_df)

    if args.control == "shuffle":
        rng = np.random.default_rng(args.seed)
        uniq = np.unique(groups)
        subj_label = {s: int(y[groups == s][0]) for s in uniq}
        labels = np.array([subj_label[s] for s in uniq])
        rng.shuffle(labels)                      # permute labels across subjects
        permuted = dict(zip(uniq, labels))
        y = np.array([permuted[s] for s in groups])
        print(f"[shuffle seed={args.seed}] permuted subject labels "
              f"(class counts preserved: {np.bincount(labels).tolist()})", flush=True)

    print(f"  data {X.shape} classes={np.bincount(y).tolist()} "
          f"subjects={len(np.unique(groups))}", flush=True)

    def fit_predict(X_tr, y_tr, X_te, strategy, k):
        import torch
        torch.manual_seed(42 + k)
        model = rts._build(args.model, X_tr.shape[1], X_tr.shape[2], int(np.unique(y_tr).size))
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        net = rts._net(model, y_tr, rts.MAX_EPOCHS, dev)
        net.fit(X_tr.astype(np.float32), y_tr)
        if hasattr(net.optimizer_, "eval"):
            net.optimizer_.eval()
        return net.predict_proba(X_te.astype(np.float32))[:, 1]

    tag = f"{args.model}_{args.control}" + (f"_seed{args.seed}" if args.control == "shuffle" else "")
    ft_cv.run_cv(tag, cshort, "control", "epoch", args.out_dir,
                 args.label_csv, X, y, groups, fit_predict, n_splits=5)


if __name__ == "__main__":
    main()
