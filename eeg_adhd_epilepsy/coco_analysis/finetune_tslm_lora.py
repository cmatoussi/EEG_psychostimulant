"""LoRA finetuning of MOIRAI / NeuroLM via a self-contained driver.

These two models are NOT in coco-pipe's backend registry, and peft/transformers
is version-broken on ComputeCanada (transformers pins huggingface-hub<1.0 but the
cluster ships 1.24), so we inject LoRA MANUALLY (a few lines, zero extra deps) and
run a plain PyTorch train loop with Schedule-Free AdamW -- mirroring the ray_tuned
tune->finetune flow used for the braindecode FMs.

LoRA config is fixed (see LORA). The old Optuna stage tuned on a split that
overlapped every reported fold (tune seed 0 vs eval seed 42), inflating all five;
it has been removed. Only the fine-tune stage remains:
  5-fold StratifiedGroupKFold, {ft_only,lp_ft} x {epoch,subject} ->
  ray_tuned/{strat}_{level}/results_{model}_{cond}.json

The wrapped module is  raw EEG epoch (B,19,T) -> model-specific tokenization ->
base encoder (LoRA-injected, grad flows through the adapters) -> mean-pool ->
Linear head -> logits.
"""
from __future__ import annotations
import os, argparse, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.environ.get("COCO_PIPE_PATH", "/home/mat/projects/coco-pipe"))
sys.path.insert(0, str(Path(__file__).parent))
import run_analysis as ra  # noqa: E402

DATA_ROOT = ("/home/mat/projects/rrg-kjerbi/shared/eeg-adhdh-epilepsy/BIDS/"
             "derivatives/preproc/")
CH19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz",
        "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
MAX_EPOCHS = 15
LP_EPOCHS = 5
# Fixed LoRA config (shared with the braindecode driver; no per-model search).
LORA = {"r": 8, "alpha": 16, "dropout": 0.05, "lr": 1e-3}


# ------------------------- manual LoRA -------------------------
class LoRALinear(nn.Module):
    """Frozen base Linear + trainable low-rank update B@A (scaled)."""
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.scaling = alpha / max(r, 1)
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.A.t() @ self.B.t()) * self.scaling


def inject_lora(model, r, alpha, dropout, skip=("head",)):
    """Replace every nn.Linear (whose qualified name avoids `skip`) with LoRALinear."""
    n = 0
    for mod_name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            qn = f"{mod_name}.{cname}"
            if isinstance(child, nn.Linear) and not any(s in qn for s in skip):
                setattr(mod, cname, LoRALinear(child, r, alpha, dropout))
                n += 1
    return n


def _random_reinit(module):
    """Re-randomize via each submodule's default init (call BEFORE inject_lora)."""
    n = 0
    for m in module.modules():
        if hasattr(m, "reset_parameters") and callable(m.reset_parameters):
            m.reset_parameters(); n += 1
    if n == 0:
        raise RuntimeError("random-init: no module exposed reset_parameters()")
    return n


def lora_params(model):
    """All LoRA A/B parameters (regardless of current requires_grad state)."""
    ps = []
    for m in model.modules():
        if isinstance(m, LoRALinear):
            ps += [m.A, m.B]
    return ps


# ------------------------- MOIRAI wrapper -------------------------
class MoiraiClassifier(nn.Module):
    PATCH = 128

    def __init__(self, r, alpha, dropout, n_out=2, model_name="Salesforce/moirai-1.0-R-small",
                 random_init=False):
        super().__init__()
        import extract_moirai_embeddings as em
        em._install_shims()
        from uni2ts.model.moirai.module import MoiraiModule
        self.em = em
        self.moirai = MoiraiModule.from_pretrained(model_name)
        if random_init:
            n = _random_reinit(self.moirai)   # pretraining ablation: same arch, fresh weights
            print(f"  moirai RANDOM-INIT: reset {n} modules", flush=True)
        for p in self.moirai.parameters():
            p.requires_grad_(False)
        self.d_model = self.moirai.d_model
        self.max_patch = max(self.moirai.patch_sizes)
        self.n_lora = inject_lora(self.moirai, r, alpha, dropout)
        self.head = nn.Linear(self.d_model, n_out)

    def reset_head(self, n_out=2):
        self.head = nn.Linear(self.d_model, n_out).to(next(self.parameters()).device)

    def forward(self, X):  # X: (B,19,T) float tensor
        from uni2ts.common.torch_util import mask_fill, packed_attention_mask
        dev = X.device
        b = self.em._pack_epochs(X.detach().cpu().numpy(), self.PATCH, self.max_patch)
        t = {k: torch.as_tensor(v, device=dev) for k, v in b.items()}
        loc, scale = self.moirai.scaler(t["target"],
                                        t["observed_mask"] * ~t["prediction_mask"].unsqueeze(-1),
                                        t["sample_id"], t["variate_id"])
        reprs = self.moirai.in_proj((t["target"] - loc) / scale, t["patch_size"])
        reprs = mask_fill(reprs, t["prediction_mask"], self.moirai.mask_encoding.weight)
        reprs = self.moirai.encoder(reprs, packed_attention_mask(t["sample_id"]),
                                    time_id=t["time_id"], var_id=t["variate_id"])
        return self.head(reprs.mean(dim=1))


# ------------------------- NeuroLM wrapper -------------------------
class NeuroLMClassifier(nn.Module):
    def __init__(self, r, alpha, dropout, n_out=2,
                 vq="/home/mat/scratch/neurolm_ckpt/checkpoints/VQ.pt", random_init=False,
                 ch_names=None):
        super().__init__()
        sys.path.insert(0, "/home/mat/projects/NeuroLM")
        import extract_neurolm_embeddings as en
        from dataset import standard_1020
        self.en = en
        if ch_names is None:
            names = en.CH19_NL
        else:  # external montages: map through NeuroLM's channel aliases
            names = [en._NL.get(c, c).upper() for c in ch_names]
        self.chan_idx = [standard_1020.index(c) for c in names]
        self.enc = en._load_vq_encoder(vq, "cpu", random_init=random_init)
        for p in self.enc.parameters():
            p.requires_grad_(False)
        self.d_model = 768
        self.n_lora = inject_lora(self.enc, r, alpha, dropout)
        self.head = nn.Linear(self.d_model, n_out)

    def reset_head(self, n_out=2):
        self.head = nn.Linear(self.d_model, n_out).to(next(self.parameters()).device)

    def forward(self, X):  # X: (B,19,T)
        dev = X.device
        toks, ich, itime = self.en._epoch_tokens(X.detach().cpu().numpy(), self.chan_idx)
        xb = torch.as_tensor(toks, dtype=torch.float32, device=dev)
        ich_t = torch.as_tensor(ich, device=dev).unsqueeze(0).expand(xb.shape[0], -1)
        it_t = torch.as_tensor(itime, device=dev).unsqueeze(0).expand(xb.shape[0], -1)
        feats = self.enc.forward_features(xb, input_chans=ich_t, input_times=it_t)  # (B,768)
        return self.head(feats)


def build_model(model_key, cfg, n_out=2, random_init=False, ch_names=None):
    if model_key == "moirai":
        return MoiraiClassifier(cfg["r"], cfg["alpha"], cfg["dropout"], n_out,
                                random_init=random_init)
    if model_key == "neurolm":
        return NeuroLMClassifier(cfg["r"], cfg["alpha"], cfg["dropout"], n_out,
                                 random_init=random_init, ch_names=ch_names)
    raise ValueError(model_key)


# ------------------------- training -------------------------
def _sf_opt(params, lr):
    from schedulefree import AdamWScheduleFree
    return AdamWScheduleFree(params, lr=lr, weight_decay=0.01)


def fit_predict_net(net, backbone, strategy, Xtr, ytr, Xte, device, lr,
                    batch=16, max_epochs=MAX_EPOCHS, loss_log=None):
    """Shared LoRA LP-FT loop (used by every manual-LoRA driver: MOIRAI,
    NeuroLM, UBM). `net` must expose a trainable .head and forward(X)->logits;
    `backbone` is its LoRA-injected encoder. Trains on (Xtr, ytr) and returns
    P(class=1) on Xte; scoring is done by the caller (ft_cv / zenodo scripts).
    If loss_log is a dict, per-epoch mean train losses are stored under 'lp'/'ft'."""
    from sklearn.utils.class_weight import compute_class_weight
    cw = compute_class_weight("balanced", classes=np.unique(ytr), y=ytr)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=device))

    def _phase(train_head_only, epochs, lr, phase_key):
        for p in lora_params(backbone):
            p.requires_grad_(not train_head_only)   # LP: freeze LoRA; FT: unfreeze
        for p in net.head.parameters():
            p.requires_grad_(True)
        opt = _sf_opt([p for p in net.parameters() if p.requires_grad], lr)
        Xt = torch.as_tensor(Xtr, dtype=torch.float32)
        yt = torch.as_tensor(ytr, dtype=torch.long)
        net.train(); opt.train() if hasattr(opt, "train") else None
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
        return opt

    if strategy == "lp_ft":
        _phase(True, LP_EPOCHS, lr, "lp")    # linear probe: head only
    _phase(False, max_epochs, lr, "ft")      # ft: LoRA (+head) unfrozen

    # inference
    net.eval()
    proba = []
    Xt = torch.as_tensor(Xte, dtype=torch.float32)
    with torch.no_grad():
        for i in range(0, len(Xt), batch):
            xb = Xt[i:i + batch].to(device)
            p = torch.softmax(net(xb), dim=1)[:, 1]
            proba.append(p.float().cpu().numpy())
    return np.concatenate(proba)


def train_eval(model_key, cfg, strategy, Xtr, ytr, Xte, device, batch=16, max_epochs=MAX_EPOCHS,
               random_init=False, loss_log=None, ch_names=None):
    """Build the MOIRAI/NeuroLM wrapper and run the shared LP-FT loop."""
    net = build_model(model_key, cfg, random_init=random_init, ch_names=ch_names).to(device)
    backbone = net.enc if model_key == "neurolm" else net.moirai
    return fit_predict_net(net, backbone, strategy, Xtr, ytr, Xte, device, cfg["lr"],
                           batch=batch, max_epochs=max_epochs, loss_log=loss_log)


def _avg_by_subject(X, y, groups):
    u = np.unique(groups)
    Xs = np.stack([X[groups == g].mean(0) for g in u]).astype(np.float32)
    ys = np.array([int(y[groups == g][0]) for g in u])
    return Xs, ys, u


def load_data(condition, level, label_csv=None, smoke=False):
    label_csv = ra.resolve_label_csv(condition, label_csv)
    config = {"paths": {"data_root": DATA_ROOT},
              "signal": {"sfreq": 200.0, "conditions": [condition], "epoch_desc": "base",
                         "ch_names": CH19}}
    label_df = ra.normalize_label_df(__import__("pandas").read_csv(label_csv))
    if smoke:
        label_df = ra.smoke_subset(label_df)
    X, y, groups = ra.load_eeg_epochs(config, label_df)
    if level == "subject":
        X, y, groups = _avg_by_subject(X, y, groups)
    return X.astype(np.float32), y.astype(int), np.asarray(groups)


# ------------------------- stages -------------------------
def run_finetune(args):
    import ft_cv
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = dict(LORA)
    cshort = args.condition.replace("_baseline", "")
    print(f"[{args.model}/{cshort}/{args.strategy}/{args.level}] cfg={cfg}", flush=True)
    smoke = getattr(args, "smoke", False)
    X, y, groups = load_data(args.condition, args.level, args.label_csv, smoke=smoke)
    print(f"  data {X.shape} classes={np.bincount(y).tolist()} subj={len(np.unique(groups))}", flush=True)

    model_out = f"{args.model}_random_encoder" if getattr(args, "random_init", False) else args.model
    loss_dir = Path(args.out_dir) / "losses" / f"{model_out}_{cshort}_{args.strategy}_{args.level}"

    def fit_predict(X_tr, y_tr, X_te, strategy, k):
        torch.manual_seed(42 + k)   # same init per fold across strategies
        loss_log = {}
        proba = train_eval(args.model, cfg, strategy, X_tr, y_tr, X_te, dev,
                           batch=args.batch, max_epochs=MAX_EPOCHS,
                           random_init=getattr(args, "random_init", False),
                           loss_log=loss_log)
        loss_dir.mkdir(parents=True, exist_ok=True)
        with open(loss_dir / f"fold{k}.json", "w") as fh:
            json.dump(loss_log, fh, indent=1)
        return proba

    ft_cv.run_cv(model_out, cshort, args.strategy, args.level, args.out_dir,
                 args.label_csv, X, y, groups, fit_predict, n_splits=2 if smoke else 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["moirai", "neurolm"])
    ap.add_argument("--condition", default="EO_baseline")
    ap.add_argument("--strategy", default="ft_only", choices=["ft_only", "lp_ft"])
    ap.add_argument("--level", default="epoch", choices=["epoch", "subject"])
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--label-csv", default=None,
                    help="override; default = earliest-per-condition file.")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--random-init", action="store_true",
                    help="random encoder (pretraining ablation); results under {model}_random_encoder")
    ap.add_argument("--smoke", action="store_true",
                    help="10-subject, 2-fold, 2-epoch crash check before submitting long jobs")
    args = ap.parse_args()
    args.label_csv = ra.resolve_label_csv(args.condition, args.label_csv)
    if args.smoke:
        global MAX_EPOCHS, LP_EPOCHS
        MAX_EPOCHS, LP_EPOCHS = 2, 1
    run_finetune(args)


if __name__ == "__main__":
    main()
