"""Nested LoRA hyperparameter search for the LP-FT arm -- the fine-tuning
analogue of the nested-head probes (probe_nested_optuna), so both arms get the
same chance to tune.

Protocol (one invocation = one (model, outer fold) cell; epilepsy, lp_ft,
epoch level):
  * 12 LoRA configs are drawn ONCE, data-independently (seed 0, identical for
    every model and fold): lr log-uniform [3e-4, 3e-3], r in {4,8,16},
    alpha = r * ratio with ratio in {1,2}, dropout in {0,0.05,0.1},
    lp_epochs in {3,5}. The incumbent fixed recipe
    (r8/alpha16/drop0.05/lr1e-3/lp5) is appended as config #12.
  * Outer folds: the exact ft_cv split (StratifiedGroupKFold(5, shuffle,
    seed 42)); this script trains/evaluates ONE of them (--fold).
  * Inner split of the outer-train subjects: first split of
    StratifiedGroupKFold(5, shuffle, seed 1000+fold) -> grouped, stratified,
    ~80/20. The outer test fold is never touched by any selection step.
  * Successive halving: all 13 configs run SCREEN_EPOCHS (4) FT epochs on the
    inner split; the top TOP_K (4) by inner subject-pooled ROC-AUC, plus the
    incumbent (always promoted), run the full FULL_EPOCHS (15). The rung-2
    winner (inner AUC) is retrained on the complete outer-train fold and
    scored once on the outer test fold (subject-pooled bal_acc / AUC, plus
    epoch-level, plus raw predictions).
  * Every training call reseeds torch.manual_seed(42+fold): same init
    conditions across configs, matching the fixed-recipe runs.

Selection metric is inner ROC-AUC (as in the nested-head Optuna); the
reported metric stays outer subject-pooled balanced accuracy.

Output: {out}/nested_{model}_{cond}_fold{k}.json with the config table
(screen + rung-2 inner AUCs), the winner, outer scores, test predictions,
and provenance.

Model families / envs (same routing as the fixed-recipe sweeps):
  labram,eegpt,biot,reve : ep2 + COCO_PIPE_PATH=coco-pipe-integration
                           (run_finetune_lora backends)
  cbramod,luna           : ep3 + coco-pipe-dimred via nested_ab_bd21.py
  moirai,neurolm         : /home/mat/ep + tslm PYTHONPATH (finetune_tslm_lora)
  ubm                    : ep_ubm + arrow module (finetune_ubm_lora)
"""
from __future__ import annotations
import os, sys, json, argparse
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("COCO_PIPE_PATH", "/home/mat/projects/coco-pipe"))
sys.path.insert(0, str(Path(__file__).parent))

BD_MODELS = ("labram", "eegpt", "biot", "reve", "cbramod", "luna")
TSLM_MODELS = ("moirai", "neurolm")
N_CONFIGS = 12
CONFIG_SEED = 0
SCREEN_EPOCHS = 4
FULL_EPOCHS = 15
TOP_K = 4
INCUMBENT = {"lr": 1e-3, "r": 8, "alpha": 16, "dropout": 0.05, "lp_epochs": 5}
DEFAULT_BATCH = {"labram": 8, "moirai": 16, "neurolm": 16, "ubm": 16}


def sample_configs(n=N_CONFIGS, seed=CONFIG_SEED):
    """The fixed, data-independent config list (+ incumbent last)."""
    rng = np.random.default_rng(seed)
    cfgs = []
    for _ in range(n):
        r = int(rng.choice([4, 8, 16]))
        cfgs.append({"lr": float(10 ** rng.uniform(np.log10(3e-4), np.log10(3e-3))),
                     "r": r, "alpha": int(r * rng.choice([1, 2])),
                     "dropout": float(rng.choice([0.0, 0.05, 0.1])),
                     "lp_epochs": int(rng.choice([3, 5]))})
    cfgs.append(dict(INCUMBENT))
    return cfgs


def pooled_scores(proba, y, groups):
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    proba = np.nan_to_num(np.asarray(proba, float), nan=0.5, posinf=1.0, neginf=0.0)
    g = pd.DataFrame({"s": groups, "p": proba, "y": y}).groupby("s").mean()
    ys = g["y"].round().astype(int)
    return {"bal_acc_subject": float(balanced_accuracy_score(ys, (g["p"] >= 0.5).astype(int))),
            "auc_subject": float(roc_auc_score(ys, g["p"])),
            "bal_acc_epoch": float(balanced_accuracy_score(
                y, (proba >= 0.5).astype(int))),
            "auc_epoch": float(roc_auc_score(y, proba)),
            "n_subjects": int(g.shape[0])}


# ------------------------- per-family data + fit -------------------------
def setup_braindecode(model, condition, label_csv, smoke, batch):
    import run_finetune_lora as rfl
    from run_analysis import (load_eeg_epochs, normalize_label_df,
                              smoke_subset, _prep_model_data)
    from coco_pipe.decoding.foundation_models.estimators import prepare_backend
    config = {"paths": {"data_root": "/home/mat/projects/rrg-kjerbi/shared/"
                        "eeg-adhdh-epilepsy/BIDS/derivatives/preproc/"},
              "signal": {"sfreq": 200.0, "conditions": [condition],
                         "epoch_desc": "base", "ch_names": rfl.CH19
                         if hasattr(rfl, "CH19") else
                         ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3",
                          "Cz", "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]}}
    label_df = normalize_label_df(pd.read_csv(label_csv))
    if smoke:
        label_df = smoke_subset(label_df)
    X, y, groups = load_eeg_epochs(config, label_df)
    X, y, groups, ch_names = _prep_model_data(X, y, groups, model, config["signal"])
    sfreq = float(config["signal"]["sfreq"])
    bkw_base = {"lora_target_modules": "all-linear"}
    if model in {"labram", "bendr"}:
        bkw_base["interpolate_channels"] = True

    def fit(cfg, ft_epochs, Xtr, ytr, Xte, seed):
        import torch
        torch.manual_seed(seed)
        rfl.MAX_EPOCHS, rfl.LP_EPOCHS, rfl.BATCH = ft_epochs, cfg["lp_epochs"], batch
        bkw = dict(bkw_base, lora_r=cfg["r"], lora_alpha=cfg["alpha"],
                   lora_dropout=cfg["dropout"])
        prepared = prepare_backend(model, X=Xtr, backend="auto", n_outputs=2,
                                   device="auto", train_mode="lora", sfreq=sfreq,
                                   ch_names=ch_names, backend_kwargs=bkw)
        backend = prepared.backend
        net = rfl._fit(backend, prepared.adapt(Xtr), ytr, cfg, "lp_ft")
        return net.predict_proba(
            rfl._phase_input(backend, prepared.adapt(Xte)))[:, 1]

    return X, np.asarray(y).astype(int), np.asarray(groups), fit


def setup_tslm(model, condition, label_csv, smoke, batch):
    import torch
    import finetune_tslm_lora as ftl
    X, y, groups = ftl.load_data(condition, "epoch", label_csv, smoke=smoke)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def fit(cfg, ft_epochs, Xtr, ytr, Xte, seed):
        torch.manual_seed(seed)
        ftl.LP_EPOCHS = cfg["lp_epochs"]   # read by fit_predict_net
        return ftl.train_eval(model, cfg, "lp_ft", Xtr, ytr, Xte, dev,
                              batch=batch, max_epochs=ft_epochs)

    return X, y, groups, fit


def setup_ubm(condition, label_csv, smoke, batch):
    import torch
    import finetune_tslm_lora as ftl
    from finetune_ubm_lora import load_ubm_windows, train_eval
    Xw, pos, y, groups = load_ubm_windows(condition, label_csv, smoke=smoke)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def fit(cfg, ft_epochs, Xtr, ytr, Xte, seed):
        torch.manual_seed(seed)
        ftl.LP_EPOCHS = cfg["lp_epochs"]   # read by fit_predict_net
        return train_eval(cfg, "lp_ft", pos, Xtr, ytr, Xte, dev,
                          batch=batch, max_epochs=ft_epochs)

    return Xw, y, groups, fit


# ------------------------- search -------------------------
def inner_split(X, y, groups, tr, fold, n_splits=5, seed_base=1000):
    """Grouped, stratified ~80/20 split of the outer-train indices. Retries
    with bumped seeds in the (tiny-cohort) event of a single-class val set."""
    from sklearn.model_selection import StratifiedGroupKFold
    for bump in range(5):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                    random_state=seed_base + fold + 101 * bump)
        itr_rel, iva_rel = next(iter(sgkf.split(X[tr], y[tr], groups[tr])))
        itr, iva = tr[itr_rel], tr[iva_rel]
        if len(np.unique(y[iva])) == 2 and len(np.unique(y[itr])) == 2:
            return itr, iva
    raise RuntimeError("could not build a two-class inner split")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--fold", type=int, required=True, help="outer fold 0-4")
    ap.add_argument("--condition", default="EO_baseline")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label-csv", default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="10 subjects, 2 outer folds, 3 configs, 1/2-epoch rungs")
    args = ap.parse_args()
    from run_analysis import resolve_label_csv, git_commit
    from sklearn.model_selection import StratifiedGroupKFold

    label_csv = resolve_label_csv(args.condition, args.label_csv)
    cshort = args.condition.replace("_baseline", "")
    done = Path(args.out_dir) / f"nested_{args.model}_{cshort}_fold{args.fold}.json"
    if done.exists() and not args.smoke:
        # dual-cluster dedup: requeues/duplicates exit free
        print(f"SKIP: {done} already exists", flush=True)
        return
    batch = args.batch or DEFAULT_BATCH.get(args.model, 32)
    n_outer = 2 if args.smoke else 5
    screen_ep, full_ep = (1, 2) if args.smoke else (SCREEN_EPOCHS, FULL_EPOCHS)

    if args.model == "ubm":
        X, y, groups, fit = setup_ubm(args.condition, label_csv, args.smoke, batch)
    elif args.model in TSLM_MODELS:
        X, y, groups, fit = setup_tslm(args.model, args.condition, label_csv,
                                       args.smoke, batch)
    elif args.model in BD_MODELS:
        X, y, groups, fit = setup_braindecode(args.model, args.condition,
                                              label_csv, args.smoke, batch)
    else:
        raise ValueError(args.model)
    print(f"[nested/{args.model}/{cshort}/fold{args.fold}] X {X.shape} "
          f"classes={np.bincount(y).tolist()} subj={len(np.unique(groups))} "
          f"batch={batch}", flush=True)

    configs = sample_configs()
    if args.smoke:
        configs = configs[:2] + [configs[-1]]
    inc_idx = len(configs) - 1   # incumbent is always last

    # outer split: identical to ft_cv (seed 42) -- pick this job's fold
    sgkf = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=42)
    splits = list(sgkf.split(X, y, groups))
    tr, te = splits[args.fold]
    itr, iva = inner_split(X, y, groups, tr, args.fold,
                           n_splits=2 if args.smoke else 5)
    seed = 42 + args.fold
    print(f"  outer train {len(np.unique(groups[tr]))} subj / test "
          f"{len(np.unique(groups[te]))} subj; inner "
          f"{len(np.unique(groups[itr]))}/{len(np.unique(groups[iva]))} subj",
          flush=True)

    # rung 1: screen all configs at screen_ep FT epochs on the inner split
    table = []
    for i, cfg in enumerate(configs):
        p = fit(cfg, screen_ep, X[itr], y[itr], X[iva], seed)
        sc = pooled_scores(p, y[iva], groups[iva])
        table.append({"config": cfg, "idx": i, "incumbent": i == inc_idx,
                      "screen_auc": sc["auc_subject"],
                      "screen_bacc": sc["bal_acc_subject"]})
        print(f"  screen {i}{' (incumbent)' if i == inc_idx else '':<12} "
              f"{cfg} -> auc {sc['auc_subject']:.3f}", flush=True)

    # rung 2: top-K by screen AUC, plus the incumbent (always promoted)
    order = sorted(range(len(table)), key=lambda i: -table[i]["screen_auc"])
    promoted = sorted(set(order[:TOP_K]) | {inc_idx})
    for i in promoted:
        p = fit(configs[i], full_ep, X[itr], y[itr], X[iva], seed)
        sc = pooled_scores(p, y[iva], groups[iva])
        table[i]["full_auc"] = sc["auc_subject"]
        table[i]["full_bacc"] = sc["bal_acc_subject"]
        print(f"  full   {i} -> auc {sc['auc_subject']:.3f}", flush=True)

    win = max(promoted, key=lambda i: table[i]["full_auc"])
    print(f"  winner: config {win} {configs[win]}", flush=True)

    # final: retrain winner on the complete outer-train, score outer test ONCE
    p_te = fit(configs[win], full_ep, X[tr], y[tr], X[te], seed)
    outer = pooled_scores(p_te, y[te], groups[te])
    print(f"  OUTER fold {args.fold}: bacc_subj={outer['bal_acc_subject']:.3f} "
          f"auc_subj={outer['auc_subject']:.3f}", flush=True)

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    res = {"model": args.model, "condition": cshort, "fold": args.fold,
           "strategy": "lp_ft", "level": "epoch",
           "protocol": {"n_configs": len(configs), "config_seed": CONFIG_SEED,
                        "screen_epochs": screen_ep, "full_epochs": full_ep,
                        "top_k": TOP_K, "inner_seed": 1000 + args.fold,
                        "outer_seed": 42, "torch_seed": seed, "batch": batch,
                        "selection_metric": "inner subject-pooled roc_auc"},
           "table": table, "winner": {"idx": win, **configs[win]},
           "outer": outer,
           "test_predictions": {"groups": [str(g) for g in groups[te]],
                                "y": [int(v) for v in y[te]],
                                "proba": [float(v) for v in p_te]},
           "provenance": {"label_csv": str(label_csv), "git_commit": git_commit(),
                          "smoke": bool(args.smoke)}}
    f = out / f"nested_{args.model}_{cshort}_fold{args.fold}.json"
    f.write_text(json.dumps(res, indent=1))
    print(f"--> wrote {f}", flush=True)


if __name__ == "__main__":
    main()
