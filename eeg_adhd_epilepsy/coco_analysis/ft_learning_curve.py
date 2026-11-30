"""Learning curve for LoRA fine-tuning (lp_ft, epoch level): train on a
stratified subsample of each outer fold's training subjects, evaluate
subject-pooled on the FULL test fold.

Reuses run_finetune_lora's _fit/_phase_input/LORA verbatim, so each cell is the
production lp_ft pipeline with a smaller training pool. Subsampling matches
scratch_learning_curve.py (proportional over label x sex x age_group, >=1 per
non-empty stratum; rng seed 1000*fold + seed). Fold structure matches ft_cv
(StratifiedGroupKFold, 5 splits, seed 42).

Usage:
    python ft_learning_curve.py --model cbramod --condition EC_baseline \
        --size 120 --seed 0 --out-dir .../learning_curve
"""
from __future__ import annotations
import os, json, argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("COCO_PIPE_PATH", "/home/mat/projects/coco-pipe"))
sys.path.insert(0, str(Path(__file__).parent))
import run_finetune_lora as rfl  # noqa: E402
from run_analysis import (  # noqa: E402
    load_eeg_epochs, normalize_label_df, resolve_label_csv, _prep_model_data)
from scratch_learning_curve import stratified_subsample  # noqa: E402

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score


def main():
    from coco_pipe.decoding.foundation_models.estimators import prepare_backend

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-seed", type=int, default=0,
                    help="network-init seed offset; 0 = production init (42+fold)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label-csv", default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny subset, 2 folds, 2/1 training epochs (CPU-friendly)")
    args = ap.parse_args()
    args.label_csv = resolve_label_csv(args.condition, args.label_csv)
    cshort = args.condition.replace("_baseline", "")
    rfl.BATCH = args.batch
    n_splits = 5
    if args.smoke:
        rfl.MAX_EPOCHS, rfl.LP_EPOCHS, n_splits = 2, 1, 2

    config = {"paths": {"data_root": "/home/mat/projects/rrg-kjerbi/shared/eeg-adhdh-epilepsy/"
                        "BIDS/derivatives/preproc/"},
              "signal": {"sfreq": 200.0, "conditions": [args.condition], "epoch_desc": "base",
                         "ch_names": ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3",
                                      "Cz", "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]}}
    label_df = normalize_label_df(pd.read_csv(args.label_csv))
    if args.smoke:
        from run_analysis import smoke_subset
        label_df = smoke_subset(label_df)
    X, y, groups = load_eeg_epochs(config, label_df)
    X, y, groups, ch_names = _prep_model_data(X, y, groups, args.model, config["signal"])
    groups = np.asarray(groups).astype(str)
    sfreq = float(config["signal"]["sfreq"])

    def norm(s):
        s = str(s)
        return str(int(s)) if s.isdigit() else s

    meta = label_df.copy()
    meta["study_id"] = meta["study_id"].map(norm)
    meta = meta.set_index("study_id")
    strat_of = (meta["epilepsy"].astype(int).astype(str) + "_" +
                meta["sex"].astype(str) + "_" + meta["age_group"].astype(str)).to_dict()

    cfg = dict(rfl.LORA)
    bkw = {"lora_r": cfg["r"], "lora_alpha": cfg["alpha"], "lora_dropout": cfg["dropout"],
           "lora_target_modules": "all-linear"}
    if args.model in {"labram", "bendr"}:
        bkw["interpolate_channels"] = True

    import torch
    print(f"[lc-ft {args.model}/{cshort}/lp_ft] size={args.size} seed={args.seed} "
          f"batch={rfl.BATCH} data={X.shape}", flush=True)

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

        torch.manual_seed(42 + k + 10000 * args.init_seed)  # init_seed 0 = production init
        prepared = prepare_backend(args.model, X=X[sel], backend="auto", n_outputs=2,
                                   device="auto", train_mode="lora", sfreq=sfreq,
                                   ch_names=ch_names, backend_kwargs=bkw)
        backend = prepared.backend
        net = rfl._fit(backend, prepared.adapt(X[sel]), y[sel], cfg, "lp_ft")
        prob = net.predict_proba(rfl._phase_input(backend, prepared.adapt(X[te])))[:, 1]

        agg = pd.DataFrame({"s": groups[te], "p": prob, "y": y[te]}).groupby("s").mean()
        ba = balanced_accuracy_score(agg["y"].round().astype(int),
                                     (agg["p"] >= 0.5).astype(int))
        folds.append(dict(fold=k, n_train_subj=int(len(chosen)), n_train_epochs=int(len(sel)),
                          n_test_subj=int(agg.shape[0]), bal_acc_subject=float(ba)))
        print(f"  fold {k}: n_train={len(chosen)} subj-BA={ba:.3f}", flush=True)
        del net, backend, prepared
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
