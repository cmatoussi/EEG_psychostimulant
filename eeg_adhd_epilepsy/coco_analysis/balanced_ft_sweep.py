"""Fine-tuning RETRAINED inside a class-balanced undersampled epilepsy cohort.

One invocation = one (model, condition, undersampling-seed) cell: build the
balanced cohort (all controls + per sex x age x comorbidity stratum matched
positive draw; 0-4 y excluded), then stratified-grouped 5-fold CV with the
production lp_ft LoRA pipeline (or scratch shallow CNN / TSLM LoRA driver),
epoch probabilities pooled per subject, accuracy @0.5 (= balanced accuracy on
these ~50/50 cohorts). This mirrors the extraction tier of the
balanced_undersample analysis exactly (same draws, same splitter), so the
fold-level SDs are directly comparable.

Usage:
  python balanced_ft_sweep.py --model cbramod --condition EC --seed 0 \
      --out-dir /home/mat/scratch/results/ft_corrected/balanced_undersample
  (moirai/neurolm need the old env + their PYTHONPATH, like the TSLM sweeps)
"""
from __future__ import annotations
import os, json, argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("COCO_PIPE_PATH", "/home/mat/projects/coco-pipe"))
sys.path.insert(0, str(Path(__file__).parent))
import run_analysis as ra  # noqa: E402

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

CH19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz",
        "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
TSLM = {"moirai", "neurolm"}


def norm(s):
    s = str(s)
    return str(int(s)) if s.isdigit() else s


def balanced_label_df(cond, seed):
    lab = pd.read_csv(f"/home/mat/scratch/labels_earliest_{cond}.csv")
    lab["study_id_n"] = lab["study_id"].map(norm)
    lab = lab[lab["age_group"] != "0-4"].copy()
    como = np.select(
        [(lab.adhd == 1) & (lab.autism == 1), (lab.adhd == 1), (lab.autism == 1)],
        ["both", "adhd", "asd"], default="none")
    lab["stratum"] = lab.sex.astype(str) + "|" + lab.age_group.astype(str) + "|" + como
    rng = np.random.default_rng(seed)
    keep = list(lab.index[lab.epilepsy == 0])
    for st, cell in lab[lab.epilepsy == 1].groupby("stratum"):
        n_neg = int(((lab.epilepsy == 0) & (lab.stratum == st)).sum())
        take = min(n_neg, len(cell))
        if take:
            keep.extend(rng.choice(cell.index.to_numpy(), take, replace=False))
    out = lab.loc[sorted(keep)].drop(columns=["study_id_n", "stratum"])
    print(f"balanced cohort seed {seed}: n={len(out)} "
          f"(pos={int(out.epilepsy.sum())}, neg={int((out.epilepsy == 0).sum())})",
          flush=True)
    return out


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--condition", required=True, choices=["EC", "EO"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    is_scratch = args.model in ("shallow", "eegnet")
    is_tslm = args.model in TSLM

    label_df = balanced_label_df(args.condition, args.seed)
    label_df = ra.normalize_label_df(label_df)
    if args.smoke:
        label_df = label_df.groupby("epilepsy", group_keys=False).head(8)

    config = {"paths": {"data_root": "/home/mat/projects/rrg-kjerbi/shared/"
                        "eeg-adhdh-epilepsy/BIDS/derivatives/preproc/"},
              "signal": {"sfreq": 200.0, "conditions": [f"{args.condition}_baseline"],
                         "epoch_desc": "base", "ch_names": CH19}}
    X, y, groups = ra.load_eeg_epochs(config, label_df)
    ch_names = CH19
    if not (is_scratch or is_tslm):
        X, y, groups, ch_names = ra._prep_model_data(X, y, groups, args.model,
                                                     config["signal"])
    groups = np.asarray(groups).astype(str)
    y = np.asarray(y).astype(int)
    print(f"[{args.model} {args.condition} seed{args.seed}] X {X.shape} "
          f"subjects={len(np.unique(groups))}", flush=True)

    if is_scratch:
        import run_train_scratch as rts
        if args.smoke:
            rts.MAX_EPOCHS = 2
    elif is_tslm:
        import finetune_tslm_lora as ftl
        if args.smoke:
            ftl.MAX_EPOCHS, ftl.LP_EPOCHS = 2, 1
    else:
        import run_finetune_lora as rfl
        from coco_pipe.decoding.foundation_models.estimators import prepare_backend
        if args.smoke:
            rfl.MAX_EPOCHS, rfl.LP_EPOCHS = 2, 1
        rfl.BATCH = args.batch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sgkf = StratifiedGroupKFold(n_splits=2 if args.smoke else 5, shuffle=True,
                                random_state=42)
    folds = []
    for k, (tr, te) in enumerate(sgkf.split(X, y, groups)):
        torch.manual_seed(42 + k)
        if is_scratch:
            model = rts._build(args.model, X.shape[1], X.shape[2], 2)
            net = rts._net(model, y[tr], rts.MAX_EPOCHS, dev)
            net.fit(X[tr].astype(np.float32), y[tr])
            if hasattr(net.optimizer_, "eval"):
                net.optimizer_.eval()
            prob = net.predict_proba(X[te].astype(np.float32))[:, 1]
        elif is_tslm:
            import finetune_tslm_lora as ftl
            prob = ftl.train_eval(args.model, dict(ftl.LORA), "lp_ft",
                                  X[tr], y[tr], X[te], dev, batch=16,
                                  max_epochs=ftl.MAX_EPOCHS)
        else:
            cfg = dict(rfl.LORA)
            bkw = {"lora_r": cfg["r"], "lora_alpha": cfg["alpha"],
                   "lora_dropout": cfg["dropout"], "lora_target_modules": "all-linear"}
            if args.model in {"labram", "bendr"}:
                bkw["interpolate_channels"] = True
            prepared = prepare_backend(args.model, X=X[tr], backend="auto",
                                       n_outputs=2, device="auto", train_mode="lora",
                                       sfreq=200.0, ch_names=ch_names,
                                       backend_kwargs=bkw)
            backend = prepared.backend
            net = rfl._fit(backend, prepared.adapt(X[tr]), y[tr], cfg, "lp_ft")
            prob = net.predict_proba(rfl._phase_input(backend,
                                                      prepared.adapt(X[te])))[:, 1]
            del net, backend, prepared
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        agg = pd.DataFrame({"s": groups[te], "p": prob, "y": y[te]}).groupby("s").mean()
        yt = agg["y"].round().astype(int)
        pred = (agg["p"] >= 0.5).astype(int)
        folds.append(dict(fold=k, n_test_subjects=int(len(agg)),
                          acc=float(accuracy_score(yt, pred)),
                          bacc=float(balanced_accuracy_score(yt, pred)),
                          roc=float(roc_auc_score(yt, agg["p"]))))
        print(f"  fold {k}: acc={folds[-1]['acc']:.3f} bacc={folds[-1]['bacc']:.3f}",
              flush=True)

    accs = [f["acc"] for f in folds]
    out = dict(model=args.model, condition=args.condition, seed=args.seed,
               strategy="scratch" if is_scratch else "lp_ft",
               acc_mean=float(np.mean(accs)),
               acc_sd=float(np.std(accs, ddof=1)) if len(accs) > 1 else None,
               folds=folds,
               provenance=dict(cohort="balanced undersample (all controls + "
                               "stratum-matched positive draw)",
                               cv="StratifiedGroupKFold5 by subject", split_seed=42))
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    fp = Path(args.out_dir) / f"{args.model}_{args.condition}_seed{args.seed}.json"
    fp.write_text(json.dumps(out, indent=2))
    print(f"wrote {fp}  acc={out['acc_mean']:.3f}", flush=True)


if __name__ == "__main__":
    main()
