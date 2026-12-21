"""LoRA finetuning of the Universal Brain Model (Meta, universal-brain-base).

Mirrors finetune_tslm_lora.py (MOIRAI/NeuroLM): manual LoRA injection into the
encoder's Linears, fixed recipe (r8/alpha16/dropout0.05/lr1e-3), two-phase
LP-FT with Schedule-Free AdamW, class-weighted loss, per-fold torch seeds
42+k, grouped 5-fold CV scored by ft_cv (subject-pooled bacc is the reported
number).

UBM-specific pieces:
  * inputs are the official processor's outputs, precomputed once per subject
    (robust scaling uses only that subject's own recording -> no cross-subject
    leakage): one 8-s window per 10-s epoch -> x (n,19,1600) float32; channel
    positions are montage constants, identical for every subject.
  * the encoder is loaded through neuraltrain's load_encoder directly
    (universal_brain.load_encoder wraps it in a no-grad inference wrapper).

Runs in the ep_ubm venv (python 3.12 + arrow module) on GPU:
    module load python/3.12.4 arrow
    source /home/mat/ep_ubm/bin/activate
    export COCO_PIPE_PATH=/home/mat/projects/coco-pipe-integration \
           HF_HOME=/home/mat/scratch/hf_cache HF_HUB_OFFLINE=1 \
           EEG_PREPROC_DIR=/home/mat/scratch/preproc_epochs_base
    python finetune_ubm_lora.py --condition EO_baseline --strategy lp_ft \
        --level epoch --out-dir /home/mat/scratch/results/clean_results/finetuning
"""
from __future__ import annotations
import os, sys, json, argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.environ.get("COCO_PIPE_PATH",
                                  "/home/mat/projects/coco-pipe-integration"))
sys.path.insert(0, str(Path(__file__).parent))

import run_analysis as ra  # noqa: E402
from finetune_tslm_lora import (  # noqa: E402
    LORA, MAX_EPOCHS, LP_EPOCHS, inject_lora, lora_params, _sf_opt,
    _random_reinit)
import extract_ubm_embeddings as ex  # noqa: E402

CH19 = ex.CH19


# ------------------------- data: processor windows -------------------------
def load_ubm_windows(condition, label_csv=None, smoke=False):
    """All epochs of the cohort as UBM processor windows.

    Returns Xw (n,19,1600) float32, positions (19,3) float32, y, groups."""
    import mne
    import pandas as pd
    from universal_brain import load_processor

    label_csv = ra.resolve_label_csv(condition, label_csv)
    config = {"paths": {"data_root": "/home/mat/projects/rrg-kjerbi/shared/"
                        "eeg-adhdh-epilepsy/BIDS/derivatives/preproc/"},
              "signal": {"sfreq": 200.0, "conditions": [condition],
                         "epoch_desc": "base", "ch_names": CH19}}
    label_df = ra.normalize_label_df(pd.read_csv(label_csv))
    if smoke:
        label_df = ra.smoke_subset(label_df)
    X, y, groups = ra.load_eeg_epochs(config, label_df)
    groups = np.asarray(groups).astype(str)
    proc = load_processor("base", device="eeg")
    montage = mne.channels.make_standard_montage("standard_1020")

    xs, pos = [], None
    for s in np.unique(groups):
        m = groups == s
        cont = np.concatenate(list(X[m]), axis=1)
        min_len = int(40.0 * 200.0)
        if cont.shape[1] < min_len:
            cont = np.tile(cont, int(np.ceil(min_len / cont.shape[1])))
        info = mne.create_info(CH19, 200.0, "eeg")
        raw = mne.io.RawArray(cont, info, verbose="ERROR")
        raw.set_montage(montage, match_case=False)
        starts = [ex.EPOCH_S * k for k in range(int(m.sum()))]
        inputs = proc(raw, starts=starts, duration=ex.WINDOW_S)
        xs.append(inputs["x"].numpy().astype(np.float32))
        if pos is None:
            pos = inputs["channel_positions"][0].numpy().astype(np.float32)
    # subject blocks are in np.unique order -> reorder y/groups to match
    order = np.argsort(groups, kind="stable")
    ys = y[order].astype(int)
    gs = groups[order]
    Xw = np.concatenate(xs, axis=0)
    assert len(Xw) == len(ys)
    return Xw, pos, ys, gs


# ------------------------- model -------------------------
class UBMClassifier(nn.Module):
    def __init__(self, r, alpha, dropout, positions, n_out=2, size="base",
                 random_init=False):
        super().__init__()
        from universal_brain.checkpoints import resolve
        from neuraltrain.pretrain import encoder as nt_encoder
        checkpoint, config = resolve(size, None)
        self.enc = nt_encoder.load_encoder(checkpoint, config, device="eeg")
        if random_init:
            n = _random_reinit(self.enc)
            print(f"  UBM RANDOM-INIT: reset {n} modules", flush=True)
        for p in self.enc.parameters():
            p.requires_grad_(False)
        self.n_lora = inject_lora(self.enc, r, alpha, dropout)
        with torch.no_grad():
            probe = self.enc(torch.zeros(1, len(positions), int(ex.WINDOW_S * 200)),
                             channel_positions=torch.as_tensor(positions)[None])
        self.d_model = int(probe.shape[-1])
        self.register_buffer("positions", torch.as_tensor(positions), persistent=False)
        self.head = nn.Linear(self.d_model, n_out)

    def forward(self, X):  # X: (B,19,1600) processor windows
        pos = self.positions[None].expand(X.shape[0], -1, -1)
        tokens = self.enc(X, channel_positions=pos)
        return self.head(tokens.mean(dim=1))


# ------------------------- training (tslm recipe) -------------------------
def train_eval(cfg, strategy, positions, Xtr, ytr, Xte, device, batch=16,
               max_epochs=MAX_EPOCHS, size="base", random_init=False,
               loss_log=None):
    from sklearn.utils.class_weight import compute_class_weight
    net = UBMClassifier(cfg["r"], cfg["alpha"], cfg["dropout"], positions,
                        size=size, random_init=random_init).to(device)
    cw = compute_class_weight("balanced", classes=np.unique(ytr), y=ytr)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32,
                                                   device=device))

    def _phase(train_head_only, epochs, lr, phase_key):
        for p in lora_params(net.enc):
            p.requires_grad_(not train_head_only)
        for p in net.head.parameters():
            p.requires_grad_(True)
        opt = _sf_opt([p for p in net.parameters() if p.requires_grad], lr)
        Xt = torch.as_tensor(Xtr, dtype=torch.float32)
        yt = torch.as_tensor(ytr, dtype=torch.long)
        net.train()
        if hasattr(opt, "train"):
            opt.train()
        for _ in range(epochs):
            perm = torch.randperm(len(Xt))
            losses = []
            for i in range(0, len(Xt), batch):
                idx = perm[i:i + batch]
                xb = Xt[idx].to(device); yb = yt[idx].to(device)
                opt.zero_grad()
                loss = crit(net(xb), yb)
                loss.backward(); opt.step()
                losses.append(float(loss.detach()))
            if loss_log is not None:
                loss_log.setdefault(phase_key, []).append(float(np.mean(losses)))
        if hasattr(opt, "eval"):
            opt.eval()

    if strategy == "lp_ft":
        _phase(True, LP_EPOCHS, cfg["lr"], "lp")
    _phase(False, max_epochs, cfg["lr"], "ft")

    net.eval()
    proba = []
    Xt = torch.as_tensor(Xte, dtype=torch.float32)
    with torch.no_grad():
        for i in range(0, len(Xt), batch):
            xb = Xt[i:i + batch].to(device)
            proba.append(torch.softmax(net(xb), dim=1)[:, 1].float().cpu().numpy())
    return np.concatenate(proba)


def main():
    import ft_cv
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="EO_baseline")
    ap.add_argument("--strategy", default="lp_ft", choices=["ft_only", "lp_ft"])
    ap.add_argument("--level", default="epoch", choices=["epoch"])
    ap.add_argument("--size", default="base")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--label-csv", default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = dict(LORA)
    cshort = args.condition.replace("_baseline", "")
    model_out = "ubm_random_encoder" if args.random_init else "ubm"
    print(f"[{model_out}/{cshort}/{args.strategy}/{args.level}] cfg={cfg} "
          f"size={args.size} dev={dev}", flush=True)

    Xw, pos, y, groups = load_ubm_windows(args.condition, args.label_csv,
                                          smoke=args.smoke)
    print(f"  windows {Xw.shape} classes={np.bincount(y).tolist()} "
          f"subj={len(np.unique(groups))}", flush=True)

    loss_dir = (Path(args.out_dir) / "losses" /
                f"{model_out}_{cshort}_{args.strategy}_{args.level}")

    def fit_predict(X_tr, y_tr, X_te, strategy, k):
        torch.manual_seed(42 + k)
        loss_log = {}
        proba = train_eval(cfg, strategy, pos, X_tr, y_tr, X_te, dev,
                           batch=args.batch,
                           max_epochs=2 if args.smoke else MAX_EPOCHS,
                           size=args.size, random_init=args.random_init,
                           loss_log=loss_log)
        loss_dir.mkdir(parents=True, exist_ok=True)
        (loss_dir / f"fold{k}.json").write_text(json.dumps(loss_log, indent=1))
        return proba

    ft_cv.run_cv(model_out, cshort, args.strategy, args.level, args.out_dir,
                 ra.resolve_label_csv(args.condition, args.label_csv),
                 Xw, y, groups, fit_predict, n_splits=2 if args.smoke else 5)


if __name__ == "__main__":
    main()
