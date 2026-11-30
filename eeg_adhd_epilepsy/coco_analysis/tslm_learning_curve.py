"""Learning curve for MOIRAI / NeuroLM LoRA fine-tuning (lp_ft, epoch level).

Same protocol as ft_learning_curve.py (stratified training-pool subsample per
outer fold, full test folds, subject-pooled BA) but driven through the
self-contained TSLM trainer in finetune_tslm_lora.py (these two models are not
in coco-pipe's backend registry).

Usage:
    python tslm_learning_curve.py --model moirai --condition EC_baseline \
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
import finetune_tslm_lora as ftl  # noqa: E402
from scratch_learning_curve import stratified_subsample  # noqa: E402

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["moirai", "neurolm"])
    ap.add_argument("--condition", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label-csv", default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    args.label_csv = ra.resolve_label_csv(args.condition, args.label_csv)
    cshort = args.condition.replace("_baseline", "")
    max_epochs = ftl.MAX_EPOCHS
    if args.smoke:
        ftl.MAX_EPOCHS, ftl.LP_EPOCHS, max_epochs = 2, 1, 2

    X, y, groups = ftl.load_data(args.condition, "epoch", args.label_csv, smoke=args.smoke)
    groups = np.asarray(groups).astype(str)

    def norm(s):
        s = str(s)
        return str(int(s)) if s.isdigit() else s

    label_df = ra.normalize_label_df(pd.read_csv(args.label_csv))
    meta = label_df.copy()
    meta["study_id"] = meta["study_id"].map(norm)
    meta = meta.set_index("study_id")
    strat_of = (meta["epilepsy"].astype(int).astype(str) + "_" +
                meta["sex"].astype(str) + "_" + meta["age_group"].astype(str)).to_dict()

    cfg = dict(ftl.LORA)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[lc-tslm {args.model}/{cshort}/lp_ft] size={args.size} seed={args.seed} "
          f"batch={args.batch} data={X.shape} dev={dev}", flush=True)

    n_splits = 2 if args.smoke else 5
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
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
        prob = ftl.train_eval(args.model, cfg, "lp_ft", X[sel], y[sel], X[te], dev,
                              batch=args.batch, max_epochs=max_epochs)
        agg = pd.DataFrame({"s": groups[te], "p": prob, "y": y[te]}).groupby("s").mean()
        ba = balanced_accuracy_score(agg["y"].round().astype(int),
                                     (agg["p"] >= 0.5).astype(int))
        folds.append(dict(fold=k, n_train_subj=int(len(chosen)), n_train_epochs=int(len(sel)),
                          n_test_subj=int(agg.shape[0]), bal_acc_subject=float(ba)))
        print(f"  fold {k}: n_train={len(chosen)} subj-BA={ba:.3f}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    bas = [f["bal_acc_subject"] for f in folds]
    out = dict(model=args.model, strategy="lp_ft", cond=cshort, size=args.size,
               seed=args.seed, init_seed=args.init_seed, mean=float(np.mean(bas)),
               std=float(np.std(bas, ddof=1)) if len(bas) > 1 else None, folds=folds,
               provenance=dict(label_csv=str(args.label_csv), cv_seed=42, lora=cfg,
                               strata="epilepsy_sex_age_group"))
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    suff = f"_i{args.init_seed}" if args.init_seed else ""
    fp = Path(args.out_dir) / f"lcft_{args.model}_{cshort}_n{args.size}_seed{args.seed}{suff}.json"
    fp.write_text(json.dumps(out, indent=2))
    print(f"wrote {fp}  mean={out['mean']:.3f}", flush=True)


if __name__ == "__main__":
    main()
