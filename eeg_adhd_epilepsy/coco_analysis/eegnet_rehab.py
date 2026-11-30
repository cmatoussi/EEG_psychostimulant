"""EEGNet rehabilitation screening: find whether the scratch-EEGNet collapse
(confident all-control predictions, BA ~0.5) is a hyperparameter artifact.

Honest screening protocol: uses ONLY fold 0's training pool, split 80/20 by
subject (stratified); the real test folds are never touched. Reports subject-
pooled balanced accuracy on the inner validation split plus the collapse
signature (probability spread / fraction >0.5).

Grid dimensions: --lr, --zscore (per-epoch per-channel standardization),
--kernel (temporal kernel length, 0 = braindecode default), --epochs.

Usage:
    python eegnet_rehab.py --condition EC_baseline --lr 3e-4 --zscore 1 \
        --kernel 0 --epochs 100 --out-dir .../eegnet_rehab
"""
from __future__ import annotations
import os, json, argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("COCO_PIPE_PATH", "/home/mat/projects/coco-pipe"))
sys.path.insert(0, str(Path(__file__).parent))
import run_analysis as ra  # noqa: E402
import run_train_scratch as rts  # noqa: E402

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score


def build_eegnet(n_chans, n_times, n_out, kernel, pool_mode="mean"):
    import braindecode.models as bdm
    cls = getattr(bdm, "EEGNetv4", None) or bdm.EEGNet
    kw = dict(n_chans=n_chans, n_outputs=n_out, n_times=n_times, pool_mode=pool_mode)
    if kernel:
        for name in ("kernel_length", "kern_length"):
            try:
                return cls(**kw, **{name: kernel})
            except TypeError:
                continue
        raise TypeError("no kernel-length argument accepted")
    return cls(**kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--zscore", type=int, default=0)
    ap.add_argument("--kernel", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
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
    X, y, groups = ra.load_eeg_epochs(config, label_df)
    groups = np.asarray(groups).astype(str)

    if args.zscore:
        mu = X.mean(axis=-1, keepdims=True)
        sd = X.std(axis=-1, keepdims=True) + 1e-8
        X = ((X - mu) / sd).astype(np.float32)

    # fold 0 training pool only; inner 80/20 grouped+stratified split
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    tr0, _ = next(iter(sgkf.split(X, y, groups)))
    Xp, yp, gp = X[tr0], y[tr0], groups[tr0]
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=7)
    itr, ival = next(iter(inner.split(Xp, yp, gp)))

    import torch
    torch.manual_seed(42)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rts.LR = args.lr
    tag = f"lr{args.lr:g}_z{args.zscore}_k{args.kernel or 'def'}_e{args.epochs}"
    print(f"[rehab eegnet/{cshort}] {tag} dev={dev} "
          f"inner-train={len(np.unique(gp[itr]))} subj, val={len(np.unique(gp[ival]))} subj",
          flush=True)

    model = build_eegnet(Xp.shape[1], Xp.shape[2], int(np.unique(yp).size), args.kernel)
    net = rts._net(model, yp[itr], args.epochs, dev)
    net.fit(Xp[itr].astype(np.float32), yp[itr])
    if hasattr(net.optimizer_, "eval"):
        net.optimizer_.eval()
    prob = net.predict_proba(Xp[ival].astype(np.float32))[:, 1]

    agg = pd.DataFrame({"s": gp[ival], "p": prob, "y": yp[ival]}).groupby("s").mean()
    ba_subj = balanced_accuracy_score(agg["y"].round().astype(int),
                                      (agg["p"] >= 0.5).astype(int))
    ba_epoch = balanced_accuracy_score(yp[ival], (prob >= 0.5).astype(int))
    out = dict(cond=cshort, lr=args.lr, zscore=bool(args.zscore),
               kernel=args.kernel or "default", epochs=args.epochs,
               ba_subject=float(ba_subj), ba_epoch=float(ba_epoch),
               prob_mean=float(prob.mean()), prob_std=float(prob.std()),
               frac_above_half=float(np.mean(prob > 0.5)))
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    fp = Path(args.out_dir) / f"rehab_eegnet_{cshort}_{tag}.json"
    fp.write_text(json.dumps(out, indent=2))
    print(f"wrote {fp}\n  subj-BA={ba_subj:.3f} epoch-BA={ba_epoch:.3f} "
          f"prob mean={prob.mean():.3f} std={prob.std():.3f} "
          f"frac>0.5={np.mean(prob > 0.5):.3f}", flush=True)


if __name__ == "__main__":
    main()
