"""FT learning curve for UBM (lp_ft, epoch level) -- UBM twin of
ft_learning_curve.py, which is braindecode-backend-bound.

Protocol matched exactly: StratifiedGroupKFold(5, seed 42); per fold, train on
a stratified subsample of the training subjects (proportional over
label x sex x age_group, rng seed 1000*fold + seed, via
scratch_learning_curve.stratified_subsample) and evaluate SUBJECT-POOLED on
the full test fold; torch init seed 42+fold. Training is
finetune_ubm_lora.train_eval (fixed LoRA recipe, LP-FT phases, class weights)
on the official-processor windows.

Output: {out}/lcft_ubm_{cond}_n{size}_seed{seed}.json {mean,std,folds}
matching learning_curve_ab_bd21 file conventions.

Env: ep_ubm venv + arrow module (see finetune_ubm_lora.py docstring).
"""
from __future__ import annotations
import os, sys, json, argparse
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("COCO_PIPE_PATH",
                                  "/home/mat/projects/coco-pipe-integration"))
sys.path.insert(0, str(Path(__file__).parent))

from run_analysis import normalize_label_df, resolve_label_csv  # noqa: E402
from scratch_learning_curve import stratified_subsample  # noqa: E402
from finetune_ubm_lora import load_ubm_windows, train_eval  # noqa: E402
from finetune_tslm_lora import LORA, MAX_EPOCHS  # noqa: E402

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label-csv", default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    label_csv = resolve_label_csv(args.condition, args.label_csv)
    cshort = args.condition.replace("_baseline", "")
    n_splits = 2 if args.smoke else 5
    max_epochs = 2 if args.smoke else MAX_EPOCHS

    Xw, pos, y, groups = load_ubm_windows(args.condition, label_csv,
                                          smoke=args.smoke)
    print(f"[lc-ft ubm/{cshort}/lp_ft] size={args.size} seed={args.seed} "
          f"windows={Xw.shape}", flush=True)

    def norm(s):
        s = str(s)
        return str(int(s)) if s.isdigit() else s

    meta = normalize_label_df(pd.read_csv(label_csv)).copy()
    meta["study_id"] = meta["study_id"].map(norm)
    meta = meta.set_index("study_id")
    strat_of = (meta["epilepsy"].astype(int).astype(str) + "_" +
                meta["sex"].astype(str) + "_" + meta["age_group"].astype(str)).to_dict()

    cfg = dict(LORA)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    folds = []
    for k, (tr, te) in enumerate(sgkf.split(Xw, y, groups)):
        tr_subj = np.unique(groups[tr])
        if args.size >= len(tr_subj):
            chosen = tr_subj
        else:
            rng = np.random.default_rng(1000 * k + args.seed)
            strata = np.array([strat_of[norm(s)] for s in tr_subj])
            chosen = stratified_subsample(tr_subj, strata, args.size, rng)
        sel = tr[np.isin(groups[tr], chosen)]

        torch.manual_seed(42 + k)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        prob = train_eval(cfg, "lp_ft", pos, Xw[sel], y[sel], Xw[te], dev,
                          batch=args.batch, max_epochs=max_epochs)
        agg = pd.DataFrame({"s": groups[te], "p": prob, "y": y[te]}).groupby("s").mean()
        ba = balanced_accuracy_score(agg["y"].round().astype(int),
                                     (agg["p"] >= 0.5).astype(int))
        folds.append(float(ba))
        print(f"  fold {k}: n_train_subj={len(chosen)} subj-pooled bacc={ba:.3f}",
              flush=True)

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    res = {"model": "ubm", "cond": cshort, "size": args.size, "seed": args.seed,
           "init_seed": 0, "strategy": "lp_ft", "mean": float(np.mean(folds)),
           "std": float(np.std(folds, ddof=1)),
           "folds": [{"bal_acc_subject": v} for v in folds]}
    f = out / f"lcft_ubm_{cshort}_n{args.size}_seed{args.seed}.json"
    f.write_text(json.dumps(res, indent=2))
    print(f"--> wrote {f} (mean {res['mean']:.3f})", flush=True)


if __name__ == "__main__":
    main()
