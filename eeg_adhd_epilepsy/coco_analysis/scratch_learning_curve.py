"""Learning curve for from-scratch CNNs: train on a stratified subsample of each
outer fold's training subjects, evaluate on the FULL test fold (subject-pooled).

Subsampling is proportional over label x sex x age_group strata (>=1 subject per
non-empty stratum) so small training sets stay demographically diverse. Fold
structure matches ft_cv (StratifiedGroupKFold, 5 splits, seed 42) so the full-
size reference point is the existing scratch run.

Usage:
    python scratch_learning_curve.py --model shallow --condition EC_baseline \
        --size 120 --seed 0 --out-dir .../learning_curve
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


def stratified_subsample(ids, strata, n_target, rng):
    ids = np.asarray(ids)
    out = []
    uniq, counts = np.unique(strata, return_counts=True)
    alloc = np.maximum(1, np.round(counts / counts.sum() * n_target)).astype(int)
    while alloc.sum() > n_target:
        alloc[np.argmax(alloc)] -= 1
    for s, k in zip(uniq, alloc):
        pool = ids[strata == s]
        out.extend(rng.choice(pool, size=min(k, len(pool)), replace=False))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="shallow", choices=["shallow", "eegnet"])
    ap.add_argument("--condition", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-seed", type=int, default=0,
                    help="network-init seed offset; 0 = production init (42+fold)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label-csv", default=None)
    ap.add_argument("--smoke", action="store_true", help="2 training epochs, CPU-friendly check")
    ap.add_argument("--lr", type=float, default=None, help="override training lr")
    ap.add_argument("--zscore", type=int, default=0,
                    help="z-score each epoch per channel before input")
    ap.add_argument("--train-epochs", type=int, default=None, help="override MAX_EPOCHS")
    ap.add_argument("--tag", default=None, help="filename tag override (default: model name)")
    args = ap.parse_args()
    if args.smoke:
        rts.MAX_EPOCHS = 2
    args.label_csv = ra.resolve_label_csv(args.condition, args.label_csv)
    cshort = args.condition.replace("_baseline", "")

    config = {"paths": {"data_root": "/home/mat/projects/rrg-kjerbi/shared/eeg-adhdh-epilepsy/"
                        "BIDS/derivatives/preproc/"},
              "signal": {"sfreq": 200.0, "conditions": [args.condition], "epoch_desc": "base",
                         "ch_names": ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3",
                                      "Cz", "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]}}
    if args.lr is not None:
        rts.LR = args.lr
    if args.train_epochs is not None:
        rts.MAX_EPOCHS = args.train_epochs
    label_df = ra.normalize_label_df(pd.read_csv(args.label_csv))
    X, y, groups = ra.load_eeg_epochs(config, label_df)
    if args.zscore:
        mu = X.mean(axis=-1, keepdims=True)
        sd = X.std(axis=-1, keepdims=True) + 1e-8
        X = ((X - mu) / sd).astype(np.float32)
    # keep groups EXACTLY as loaded so StratifiedGroupKFold folds match ft_cv runs
    groups = np.asarray(groups).astype(str)

    def norm(s):
        s = str(s)
        return str(int(s)) if s.isdigit() else s

    meta = label_df.copy()
    meta["study_id"] = meta["study_id"].map(norm)
    meta = meta.set_index("study_id")
    strat_of = (meta["epilepsy"].astype(int).astype(str) + "_" +
                meta["sex"].astype(str) + "_" + meta["age_group"].astype(str)).to_dict()

    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[lc {args.model}/{cshort}] size={args.size} seed={args.seed} dev={dev} "
          f"data={X.shape}", flush=True)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = []
    for k, (tr, te) in enumerate(sgkf.split(X, y, groups)):
        tr_subj = np.unique(groups[tr])
        if args.size >= len(tr_subj):
            chosen = tr_subj
        else:
            rng = np.random.default_rng(1000 * k + args.seed)
            strata = np.array([strat_of[norm(s)] for s in tr_subj])
            chosen = stratified_subsample(tr_subj, strata, args.size, rng)
        sel = tr[np.isin(groups[tr], chosen)]

        torch.manual_seed(42 + k + 10000 * args.init_seed)
        model = rts._build(args.model, X.shape[1], X.shape[2], int(np.unique(y[sel]).size))
        net = rts._net(model, y[sel], rts.MAX_EPOCHS, dev)
        net.fit(X[sel].astype(np.float32), y[sel])
        if hasattr(net.optimizer_, "eval"):
            net.optimizer_.eval()
        prob = net.predict_proba(X[te].astype(np.float32))[:, 1]

        te_subj = groups[te]
        agg = pd.DataFrame({"s": te_subj, "p": prob, "y": y[te]}).groupby("s").mean()
        ba = balanced_accuracy_score(agg["y"].round().astype(int),
                                     (agg["p"] >= 0.5).astype(int))
        folds.append(dict(fold=k, n_train_subj=len(chosen), n_train_epochs=int(len(sel)),
                          n_test_subj=int(agg.shape[0]), bal_acc_subject=float(ba)))
        print(f"  fold {k}: n_train={len(chosen)} subj-BA={ba:.3f}", flush=True)

    bas = [f["bal_acc_subject"] for f in folds]
    out = dict(model=args.model, cond=cshort, size=args.size, seed=args.seed,
               mean=float(np.mean(bas)), std=float(np.std(bas, ddof=1)), folds=folds,
               provenance=dict(label_csv=str(args.label_csv), cv_seed=42,
                               strata="epilepsy_sex_age_group"))
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    suff = f"_i{args.init_seed}" if args.init_seed else ""
    out["init_seed"] = args.init_seed
    out["train_config"] = dict(lr=rts.LR, zscore=bool(args.zscore), max_epochs=rts.MAX_EPOCHS)
    name = args.tag or args.model
    fp = Path(args.out_dir) / f"lc_{name}_{cshort}_n{args.size}_seed{args.seed}{suff}.json"
    fp.write_text(json.dumps(out, indent=2))
    print(f"wrote {fp}  mean={out['mean']:.3f}", flush=True)


if __name__ == "__main__":
    main()
