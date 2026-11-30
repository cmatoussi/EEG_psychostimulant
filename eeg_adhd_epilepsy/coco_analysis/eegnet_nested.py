"""Nested-CV EEGNet confirmation (leak-free version of the rehab follow-up).

Per outer fold: the top-3 screening configs are trained on an inner 80/20
grouped+stratified split of THIS fold's training pool; the inner winner is
retrained on the full training pool and evaluated once on this fold's test set.
No test subject ever influences the config applied to it (a config selected
once on fold-0's training pool would leak into folds 1-4, whose test subjects
sit inside that pool -- the same cross-fold tuning leak previously removed
from the FT hyperparameter search).

One task per (fold, condition):
    python eegnet_nested.py --condition EC_baseline --fold 0 --out-dir ...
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
from eegnet_rehab import build_eegnet  # noqa: E402

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score

# top-3 from the fold-0 screening (lr, zscore, kernel, pool_mode) plus two
# max-pool variants: position-invariant pooling that survives phase-random
# oscillations and sparse transients, unlike the stock mean-pool.
CONFIGS = [(3e-4, 1, 0, "mean"), (1e-4, 0, 0, "mean"), (3e-4, 0, 100, "mean"),
           (3e-4, 1, 0, "max"), (3e-4, 0, 0, "max")]
EPOCHS = 100


def zscored(X):
    mu = X.mean(axis=-1, keepdims=True)
    sd = X.std(axis=-1, keepdims=True) + 1e-8
    return ((X - mu) / sd).astype(np.float32)


def train_eval(X, y, groups, itr, ite, lr, kernel, seed, pool_mode="mean"):
    import torch
    torch.manual_seed(seed)
    rts.LR = lr
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_eegnet(X.shape[1], X.shape[2], int(np.unique(y[itr]).size), kernel,
                         pool_mode=pool_mode)
    net = rts._net(model, y[itr], EPOCHS, dev)
    net.fit(X[itr].astype(np.float32), y[itr])
    if hasattr(net.optimizer_, "eval"):
        net.optimizer_.eval()
    prob = net.predict_proba(X[ite].astype(np.float32))[:, 1]
    agg = pd.DataFrame({"s": groups[ite], "p": prob, "y": y[ite]}).groupby("s").mean()
    ba = balanced_accuracy_score(agg["y"].round().astype(int), (agg["p"] >= 0.5).astype(int))
    del net, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return float(ba)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True)
    ap.add_argument("--fold", type=int, required=True)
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

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(X, y, groups))
    tr, te = splits[args.fold]

    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=7)
    itr_rel, ival_rel = next(iter(inner.split(X[tr], y[tr], groups[tr])))
    itr, ival = tr[itr_rel], tr[ival_rel]

    Xz = None
    inner_scores = []
    for lr, z, kern, pool in CONFIGS:
        if z and Xz is None:
            Xz = zscored(X)
        Xu = Xz if z else X
        ba = train_eval(Xu, y, groups, itr, ival, lr, kern, seed=42 + args.fold,
                        pool_mode=pool)
        inner_scores.append(dict(lr=lr, zscore=bool(z), kernel=kern or "default",
                                 pool_mode=pool, inner_ba=ba))
        print(f"  inner lr={lr:g} z={z} k={kern or 'def'} pool={pool}: BA={ba:.3f}",
              flush=True)

    best = max(range(len(CONFIGS)), key=lambda i: inner_scores[i]["inner_ba"])
    lr, z, kern, pool = CONFIGS[best]
    if z and Xz is None:
        Xz = zscored(X)
    Xu = Xz if z else X
    test_ba = train_eval(Xu, y, groups, tr, te, lr, kern, seed=42 + args.fold,
                         pool_mode=pool)
    print(f"fold {args.fold}: chose lr={lr:g} z={z} k={kern or 'def'} pool={pool} "
          f"-> test BA={test_ba:.3f}", flush=True)

    out = dict(model="eegnet_nested", cond=cshort, fold=args.fold,
               inner_scores=inner_scores, chosen=inner_scores[best],
               test_ba_subject=test_ba, n_test_subj=int(len(np.unique(groups[te]))),
               provenance=dict(label_csv=str(args.label_csv), cv_seed=42,
                               inner_seed=7, epochs=EPOCHS))
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    fp = Path(args.out_dir) / f"nested_eegnet_{cshort}_fold{args.fold}.json"
    fp.write_text(json.dumps(out, indent=2))
    print(f"wrote {fp}", flush=True)


if __name__ == "__main__":
    main()
