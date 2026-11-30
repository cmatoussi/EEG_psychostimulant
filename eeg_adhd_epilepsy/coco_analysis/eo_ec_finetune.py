"""Sanity-check task: fine-tune to decode recording condition (EC=1 vs EO=0).

Loads BOTH conditions' epochs, labels each epoch by its condition, and runs the
production lp_ft LoRA pipeline (or from-scratch shallow CNN) with 5-fold CV
grouped by PATIENT (a child's EC and EO recordings share a fold). Evaluation:
epoch probabilities pooled per RECORDING (study_id x condition), threshold 0.5,
balanced accuracy over recordings.

Usage:
    python eo_ec_finetune.py --model cbramod --out-dir .../eo_ec   # lp_ft
    python eo_ec_finetune.py --model shallow --out-dir ...         # scratch
"""
from __future__ import annotations
import os, json, argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("COCO_PIPE_PATH", "/home/mat/projects/coco-pipe"))
sys.path.insert(0, str(Path(__file__).parent))
import run_analysis as ra  # noqa: E402
import run_finetune_lora as rfl  # noqa: E402
import run_train_scratch as rts  # noqa: E402

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score

CH19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz",
        "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]


def norm(s):
    s = str(s)
    return str(int(s)) if s.isdigit() else s


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--paired-only", action="store_true",
                    help="keep only patients with recordings in BOTH conditions; "
                         "output ft_{model}_paired.json")
    args = ap.parse_args()
    is_scratch = args.model in ("shallow", "eegnet")
    if args.smoke:
        rfl.MAX_EPOCHS, rfl.LP_EPOCHS, rts.MAX_EPOCHS = 2, 1, 2
    rfl.BATCH = args.batch

    Xs, ys, rec, pat = [], [], [], []
    ch_names = CH19
    for cond, labval in (("EO_baseline", 0), ("EC_baseline", 1)):
        cshort = cond.replace("_baseline", "")
        label_csv = ra.resolve_label_csv(cond, None)
        label_df = ra.normalize_label_df(pd.read_csv(label_csv))
        if args.smoke:
            label_df = ra.smoke_subset(label_df)
        config = {"paths": {"data_root": "/home/mat/projects/rrg-kjerbi/shared/"
                            "eeg-adhdh-epilepsy/BIDS/derivatives/preproc/"},
                  "signal": {"sfreq": 200.0, "conditions": [cond], "epoch_desc": "base",
                             "ch_names": CH19}}
        X, _, groups = ra.load_eeg_epochs(config, label_df)
        if not is_scratch:
            X, _, groups, ch_names = ra._prep_model_data(
                X, np.zeros(len(X), int), groups, args.model, config["signal"])
        groups = np.asarray(groups).astype(str)
        lut = label_df.copy()
        lut["study_id"] = lut["study_id"].map(norm)
        lut = lut.set_index("study_id")["patient_id"].astype(str).to_dict()
        Xs.append(X)
        ys.append(np.full(len(X), labval))
        rec.extend(f"{norm(g)}_{cshort}" for g in groups)
        pat.extend(lut.get(norm(g), norm(g)) for g in groups)
        print(f"  loaded {cshort}: {X.shape}", flush=True)
    X = np.concatenate(Xs); y = np.concatenate(ys)
    rec = np.array(rec); pat = np.array(pat)
    del Xs
    if args.paired_only:
        both = pd.DataFrame({"p": pat, "c": [r.rsplit("_", 1)[1] for r in rec]})
        paired = set(both.groupby("p")["c"].nunique().pipe(lambda s: s[s == 2]).index)
        keep = np.isin(pat, list(paired))
        X, y, rec, pat = X[keep], y[keep], rec[keep], pat[keep]
        print(f"[eo_ec {args.model}] paired-only: {len(paired)} patients kept", flush=True)
    print(f"[eo_ec {args.model}] X {X.shape}, recordings={len(np.unique(rec))}, "
          f"patients={len(np.unique(pat))}", flush=True)

    sgkf = StratifiedGroupKFold(n_splits=2 if args.smoke else 5, shuffle=True,
                                random_state=42)
    folds, preds = [], []
    for k, (tr, te) in enumerate(sgkf.split(X, y, pat)):
        torch.manual_seed(42 + k)
        if is_scratch:
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            model = rts._build(args.model, X.shape[1], X.shape[2], 2)
            net = rts._net(model, y[tr], rts.MAX_EPOCHS, dev)
            net.fit(X[tr].astype(np.float32), y[tr])
            if hasattr(net.optimizer_, "eval"):
                net.optimizer_.eval()
            prob = net.predict_proba(X[te].astype(np.float32))[:, 1]
        else:
            from coco_pipe.decoding.foundation_models.estimators import prepare_backend
            cfg = dict(rfl.LORA)
            bkw = {"lora_r": cfg["r"], "lora_alpha": cfg["alpha"],
                   "lora_dropout": cfg["dropout"], "lora_target_modules": "all-linear"}
            if args.model in {"labram", "bendr"}:
                bkw["interpolate_channels"] = True
            prepared = prepare_backend(args.model, X=X[tr], backend="auto", n_outputs=2,
                                       device="auto", train_mode="lora", sfreq=200.0,
                                       ch_names=ch_names, backend_kwargs=bkw)
            backend = prepared.backend
            net = rfl._fit(backend, prepared.adapt(X[tr]), y[tr], cfg, "lp_ft")
            prob = net.predict_proba(rfl._phase_input(backend, prepared.adapt(X[te])))[:, 1]
            del net, backend, prepared
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        from sklearn.metrics import roc_auc_score
        agg = pd.DataFrame({"r": rec[te], "p": prob, "y": y[te]}).groupby("r").mean()
        yt = agg["y"].round().astype(int)
        ba = balanced_accuracy_score(yt, (agg["p"] >= 0.5).astype(int))
        auc = roc_auc_score(yt, agg["p"])
        folds.append(dict(fold=k, n_test_recordings=int(agg.shape[0]),
                          bal_acc_recording=float(ba), roc_auc_recording=float(auc)))
        preds.append((y[te], prob, rec[te]))
        print(f"  fold {k}: rec-BA={ba:.3f} AUC={auc:.3f}", flush=True)

    bas = [f["bal_acc_recording"] for f in folds]
    aucs = [f["roc_auc_recording"] for f in folds]
    suffix = "_paired" if args.paired_only else ""
    out = dict(model=args.model,
               strategy="scratch" if is_scratch else "lp_ft",
               target="EC_vs_EO", paired_only=bool(args.paired_only),
               mean=float(np.mean(bas)),
               std=float(np.std(bas, ddof=1)) if len(bas) > 1 else None,
               roc_mean=float(np.mean(aucs)),
               roc_std=float(np.std(aucs, ddof=1)) if len(aucs) > 1 else None,
               folds=folds,
               provenance=dict(cv="StratifiedGroupKFold5 grouped by patient_id",
                               pooling="epoch probs -> per-recording mean", seed=42))
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    fp = Path(args.out_dir) / f"ft_{args.model}{suffix}.json"
    fp.write_text(json.dumps(out, indent=2))
    import pickle
    pdir = Path(args.out_dir) / "_preds"
    pdir.mkdir(exist_ok=True)
    with open(pdir / f"{args.model}{suffix}.pkl", "wb") as fh:
        pickle.dump(preds, fh)
    print(f"wrote {fp}  mean={out['mean']:.3f}", flush=True)


if __name__ == "__main__":
    main()
