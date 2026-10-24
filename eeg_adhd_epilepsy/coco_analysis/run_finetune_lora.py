"""
Fine-tune an EEG FM with the Ray-Tune-selected LoRA hyperparameters, using
Schedule-Free AdamW (same optimizer the tuning used, so the tuned lr transfers),
full 5-fold StratifiedGroupKFold CV, on the ALL cohort.

Four variants (strategy x level):
  ft_only / lp_ft            - single-stage LoRA vs linear-probe -> LoRA (two phase)
  epoch   / subject          - train on all epochs vs on per-subject AVERAGED epochs
                               (raw epochs meaned per subject -> one input each;
                               note: averaging non-phase-locked EEG attenuates
                               oscillations, mirroring the embedding-averaging case).

LoRA config (r/alpha/dropout/lr) is fixed (see LORA). The old per-model Optuna
search tuned on a split that overlapped the reported folds, so its numbers were
optimistic; a fixed default avoids that leak with no real loss (the search was
noise-level).

Usage:
    python run_finetune_lora.py --model reve --condition EO_baseline \
        --strategy lp_ft --level subject --out-dir .../ray_tuned/lp_ft_subject
"""
from __future__ import annotations
import os, argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("COCO_PIPE_PATH", "/home/mat/projects/coco-pipe"))
sys.path.insert(0, str(Path(__file__).parent))
from run_analysis import (  # noqa: E402
    load_eeg_epochs, normalize_label_df, resolve_label_csv, _prep_model_data)

MAX_EPOCHS = 15
LP_EPOCHS = 5
BATCH = 32
_HEAD = ("final_layer", "classifier", "head")

# Fixed LoRA config for all models (what moirai/neurolm/labram already defaulted to).
LORA = {"r": 8, "alpha": 16, "dropout": 0.05, "lr": 1e-3}


def _random_reinit(backend):
    """Re-randomize backbone weights via each module's default init, leaving the
    LoRA adapters at their identity init. Same architecture and trainable budget
    as the pretrained run; the weights are the only difference."""
    n = 0
    for src in (getattr(backend, "_model", None), getattr(backend, "_backbone", None)):
        if src is None:
            continue
        for name, m in src.named_modules():
            if "lora_" in name:
                continue
            if hasattr(m, "reset_parameters") and callable(m.reset_parameters):
                m.reset_parameters(); n += 1
        break
    if n == 0:
        raise RuntimeError("random-init: no module exposed reset_parameters()")
    return n


def _average_by_subject(X, y, groups):
    uniq = np.unique(groups)
    Xs = np.stack([X[groups == g].mean(axis=0) for g in uniq]).astype(np.float32)
    ys = np.array([int(y[groups == g][0]) for g in uniq])
    return Xs, ys, uniq


def _sf_net(backend, y_tr, lr, max_epochs):
    import torch, torch.nn as nn
    from schedulefree import AdamWScheduleFree
    from skorch import NeuralNetClassifier
    from skorch.callbacks import Callback
    from sklearn.utils.class_weight import compute_class_weight

    class _SFTrainMode(Callback):
        # Schedule-Free requires optimizer.train() before the first step.
        def on_train_begin(self, net, **kw):
            opt = getattr(net, "optimizer_", None)
            if opt is not None and hasattr(opt, "train"):
                opt.train()

    out_dim = int(np.unique(y_tr).size)
    cw = compute_class_weight("balanced", classes=np.unique(y_tr), y=y_tr)
    cw_t = torch.as_tensor(cw, dtype=torch.float32).to(backend._device)
    return NeuralNetClassifier(
        module=backend._get_skorch_module(), module__backend=backend, module__output_dim=out_dim,
        device=backend._device, max_epochs=max_epochs, lr=lr, batch_size=BATCH,
        # the loader default is shuffle=False, and the data arrive subject-blocked:
        # at epoch level an unshuffled batch is one subject, hence one class
        iterator_train__shuffle=True,
        optimizer=AdamWScheduleFree, optimizer__weight_decay=0.01,
        criterion=nn.CrossEntropyLoss, criterion__weight=cw_t,
        train_split=None, callbacks=[_SFTrainMode()], verbose=0)


def _phase_input(backend, X_adapted):
    """Bring resampled microvolt epochs to the model's native input for the
    backend's CURRENT train mode. New coco-pipe applies the full convention
    (montage, reference, scale, normalization, clip) via _native_input, which
    keys off backend._train_mode -- e.g. REVE is z-scored when frozen but fed
    units of 100 uV when the backbone trains, so this must run per phase, not
    once. Old coco-pipe only had the montage step (_construct_channels)."""
    fn = getattr(backend, "_native_input", None) or getattr(backend, "_construct_channels", None)
    return fn(X_adapted) if fn is not None else X_adapted


def _fit(backend, X_adapted, y_tr, cfg, strategy, loss_log=None):
    """Fit with Schedule-Free AdamW; lp_ft does the two-phase LP->LoRA schedule.
    X_adapted is resampled but NOT yet input-conventioned; each phase applies
    _phase_input under its own train mode. If loss_log is a dict, per-epoch
    train losses are stored under 'lp'/'ft'."""
    out_dim = int(np.unique(y_tr).size)
    try:
        backend.reset_head(out_dim)          # once, before any phase
    except NotImplementedError:
        pass

    if strategy == "lp_ft":
        # Phase 1: freeze backbone LoRA (keep head + head-LoRA trainable), train head only.
        frozen, kept = [], []
        for src in (getattr(backend, "_model", None), getattr(backend, "_backbone", None)):
            if src is not None:
                for n, p in src.named_parameters():
                    if "lora_" in n and p.requires_grad:
                        if any(h in n for h in _HEAD):
                            kept.append(n)
                        else:
                            p.requires_grad = False; frozen.append(p)
                break
        if frozen and not kept:   # name matching found no head LoRA -- make it visible
            print(f"  lp_ft: no LoRA param matched head names {_HEAD}; "
                  f"phase 1 trains the plain head only", flush=True)
        saved = backend._train_mode; backend._train_mode = "frozen"
        try:
            lp = _sf_net(backend, y_tr, cfg["lr"], LP_EPOCHS)
            lp.fit(_phase_input(backend, X_adapted), y_tr)
            if loss_log is not None:
                loss_log["lp"] = [float(h["train_loss"]) for h in lp.history]
            if hasattr(lp.optimizer_, "eval"):
                lp.optimizer_.eval()         # bake averaged head weights before phase 2
        finally:                             # restore even if the LP phase fails
            for p in frozen:
                p.requires_grad = True
            backend._train_mode = saved

    net = _sf_net(backend, y_tr, cfg["lr"], MAX_EPOCHS)
    net.fit(_phase_input(backend, X_adapted), y_tr)
    if loss_log is not None:
        loss_log["ft"] = [float(h["train_loss"]) for h in net.history]
    if hasattr(net.optimizer_, "eval"):
        net.optimizer_.eval()                # schedule-free: eval weights for inference
    return net


def main():
    global BATCH
    from coco_pipe.decoding.foundation_models.estimators import prepare_backend
    import ft_cv

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--strategy", required=True, choices=["ft_only", "lp_ft"])
    ap.add_argument("--level", required=True, choices=["epoch", "subject"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label-csv", default=None,
                    help="override; default = earliest-per-condition file.")
    ap.add_argument("--batch", type=int, default=BATCH,
                    help="batch size (lower for LaBraM's 3000-sample windows to avoid OOM)")
    ap.add_argument("--smoke", action="store_true",
                    help="10-subject, 2-fold, 2-epoch crash check before submitting long jobs")
    ap.add_argument("--random-init", action="store_true",
                    help="randomize the backbone after construction (pretraining ablation); "
                         "results are written under {model}_random_encoder")
    args = ap.parse_args()
    args.label_csv = resolve_label_csv(args.condition, args.label_csv)
    BATCH = args.batch
    n_splits = 5
    if args.smoke:
        global MAX_EPOCHS, LP_EPOCHS
        MAX_EPOCHS, LP_EPOCHS, n_splits = 2, 1, 2

    cfg = dict(LORA)
    cshort = args.condition.replace("_baseline", "")
    print(f"[{args.model}/{cshort}/{args.strategy}/{args.level}] LoRA config: {cfg}", flush=True)

    # data (ALL cohort)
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
    sfreq = float(config["signal"]["sfreq"])
    if args.level == "subject":
        X, y, groups = _average_by_subject(X, y, groups)
    print(f"  data {X.shape} classes={np.bincount(y).tolist()} subjects={len(np.unique(groups))}", flush=True)

    bkw = {"lora_r": cfg["r"], "lora_alpha": cfg["alpha"], "lora_dropout": cfg["dropout"],
           "lora_target_modules": "all-linear"}
    if args.model in {"labram", "bendr"}:
        bkw["interpolate_channels"] = True

    model_out = f"{args.model}_random_encoder" if args.random_init else args.model
    loss_dir = Path(args.out_dir) / "losses" / f"{model_out}_{cshort}_{args.strategy}_{args.level}"

    def fit_predict(X_tr, y_tr, X_te, strategy, k):
        import torch
        torch.manual_seed(42 + k)   # same init per fold across strategies
        prepared = prepare_backend(args.model, X=X_tr, backend="auto", n_outputs=2,
                                   device="auto", train_mode="lora", sfreq=sfreq,
                                   ch_names=ch_names, backend_kwargs=bkw)
        backend = prepared.backend
        if args.random_init:
            n_reset = _random_reinit(backend)
            if k == 0:
                print(f"  random-init: reset {n_reset} backbone modules", flush=True)
        # prepared.adapt() only resamples; the montage construction and input
        # conventions live in backend.fit()/predict_proba(), which this driver
        # bypasses -- apply them via _phase_input (per training phase in _fit,
        # and here for inference under the final train mode).
        loss_log = {}
        net = _fit(backend, prepared.adapt(X_tr), y_tr, cfg, strategy, loss_log)
        loss_dir.mkdir(parents=True, exist_ok=True)
        with open(loss_dir / f"fold{k}.json", "w") as fh:
            json.dump(loss_log, fh, indent=1)
        return net.predict_proba(_phase_input(backend, prepared.adapt(X_te)))[:, 1]

    ft_cv.run_cv(model_out, cshort, args.strategy, args.level, args.out_dir,
                 args.label_csv, X, y, groups, fit_predict, n_splits=n_splits)


if __name__ == "__main__":
    main()
