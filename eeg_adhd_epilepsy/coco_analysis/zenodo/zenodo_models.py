"""Zenodo model tiers (reuses repo/coco-pipe machinery read-only).

--mode extract --model {cbramod,luna,reve,biot,labram,eegpt}
    frozen embeddings on the 10 mapped channels -> subject-level logreg probe
    (all / EC / EO), bacc + auc -> results/extract_{model}.json
--mode ft --model {cbramod,luna,reve,biot}   (lp_ft, fixed LoRA)
--mode ft --model shallow                     (scratch CNN)
    5-fold subject-grouped, epoch probs pooled per subject, all-resting +
    per-condition scoring -> results/ft_{model}.json
"""
from __future__ import annotations
import os, sys, json, argparse
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("COCO_PIPE_PATH",
                                  "/home/mat/projects/coco-pipe-integration"))
sys.path.insert(0, "/home/mat/projects/EEG_psychostimulant/eeg_adhd_epilepsy/coco_analysis")
import run_finetune_lora as rfl  # noqa: E402
import run_train_scratch as rts  # noqa: E402
from run_analysis import _prep_model_data  # noqa: E402

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

D = Path("/home/mat/scratch/results/zenodo_dataset")
RES = D / "results"


def grouped_eval(Xs, ys, subj):
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    bas, aucs = [], []
    for tr, te in skf.split(Xs, ys, subj):
        clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            LogisticRegression(max_iter=3000, class_weight="balanced"))
        clf.fit(Xs[tr], ys[tr])
        bas.append(balanced_accuracy_score(ys[te], clf.predict(Xs[te])))
        aucs.append(roc_auc_score(ys[te], clf.predict_proba(Xs[te])[:, 1]))
    return dict(bal_acc=float(np.mean(bas)), bal_acc_sd=float(np.std(bas, ddof=1)),
                roc_auc=float(np.mean(aucs)), roc_auc_sd=float(np.std(aucs, ddof=1)),
                n=len(ys))


def pool_scores(prob, y, keys):
    agg = pd.DataFrame({"k": keys, "p": prob, "y": y}).groupby("k").mean()
    yt = agg["y"].round().astype(int)
    return dict(bal_acc=float(balanced_accuracy_score(yt, (agg["p"] >= .5).astype(int))),
                roc_auc=float(roc_auc_score(yt, agg["p"])), n=int(len(agg)))


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["extract", "ft"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    z = np.load(D / "data/epochs.npz", allow_pickle=True)
    X = z["X"].astype(np.float32)
    y = z["y"].astype(int)
    subj = z["subject"].astype(str)
    cond = z["condition"].astype(str)
    ch10 = [str(c) for c in z["ch_names"]]
    if args.smoke:
        keep = np.isin(subj, np.unique(subj)[:16])
        X, y, subj, cond = X[keep], y[keep], subj[keep], cond[keep]
        rfl.MAX_EPOCHS, rfl.LP_EPOCHS, rts.MAX_EPOCHS = 2, 1, 2
    sig = {"sfreq": 200.0, "ch_names": ch10}
    RES.mkdir(exist_ok=True)

    # encode condition into the group key so it survives any row dropping or
    # reordering inside _prep_model_data (LaBraM re-windows epochs)
    gkey = np.array([f"{s}||{c}" for s, c in zip(subj, cond)])

    if args.mode == "extract":
        from coco_pipe.decoding.foundation_models.extraction import (
            FoundationEmbeddingExtractor)
        from coco_pipe.decoding._specs import SignalMetadata
        Xp, yp, gp, chn = _prep_model_data(X, y, gkey, args.model, sig)
        gp = np.asarray(gp).astype(str)
        cp = np.array([g.split("||")[1] for g in gp])
        gp = np.array([g.split("||")[0] for g in gp])
        bkw = {"fill_missing_channels": True} if args.model == "biot" else None
        ext = FoundationEmbeddingExtractor(args.model, device="auto",
                                           batch_size=args.batch,
                                           backend_kwargs=bkw)
        res = ext.extract(
            Xp.astype(np.float32),
            signal_metadata=SignalMetadata(sfreq=200.0, ch_names=list(chn)))
        E = np.asarray(res.window_embeddings)
        yp = np.asarray(yp)
        if len(E) != len(gp):   # extractor dropped windows -> align by window_index
            widx = np.asarray(res.window_index).astype(int)
            assert len(widx) == len(E), (len(widx), len(E))
            gp, yp, cp = gp[widx], yp[widx], cp[widx]
            print(f"[{args.model}] extractor kept {len(E)}/{len(widx)} windows",
                  flush=True)
        if len(Xp) != len(X):
            print(f"[{args.model}] prep re-windowed: {len(X)} -> {len(Xp)}", flush=True)
        print(f"[{args.model}] embeddings {E.shape}", flush=True)
        out = {"model": args.model, "mode": "extract"}
        for tag, m in (("all", np.ones(len(E), bool)),
                       ("EC", cp == "EC"), ("EO", cp == "EO")):
            df = pd.DataFrame(E[m])
            df["s"] = np.asarray(gp)[m]
            T = df.groupby("s").mean()
            ys = pd.Series(yp[m], index=np.asarray(gp)[m]).groupby(level=0).first()
            out[tag] = grouped_eval(T.to_numpy(), ys.loc[T.index].to_numpy(),
                                    T.index.to_numpy())
            print(f"  {tag}: {out[tag]}", flush=True)
        (RES / f"extract_{args.model}.json").write_text(json.dumps(out, indent=2))
        return

    # ---- ft / scratch ----
    is_scratch = args.model in ("shallow", "eegnet")
    if not is_scratch:
        from coco_pipe.decoding.foundation_models.estimators import prepare_backend
        X, y, gk_p, chn = _prep_model_data(X, y, gkey, args.model, sig)
        gk_p = np.asarray(gk_p).astype(str)
        subj = np.array([g.split("||")[0] for g in gk_p])
        cond = np.array([g.split("||")[1] for g in gk_p])
    rfl.BATCH = args.batch
    cfg = dict(rfl.LORA)
    skf = StratifiedGroupKFold(n_splits=2 if args.smoke else 5, shuffle=True,
                               random_state=42)
    folds = []
    oof_prob = np.full(len(y), np.nan)
    for k, (tr, te) in enumerate(skf.split(X, y, subj)):
        torch.manual_seed(42 + k)
        if is_scratch:
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            net = rts._net(rts._build(args.model, X.shape[1], X.shape[2], 2),
                           y[tr], rts.MAX_EPOCHS, dev)
            net.fit(X[tr].astype(np.float32), y[tr])
            if hasattr(net.optimizer_, "eval"):
                net.optimizer_.eval()
            prob = net.predict_proba(X[te].astype(np.float32))[:, 1]
        else:
            bkw = {"lora_r": cfg["r"], "lora_alpha": cfg["alpha"],
                   "lora_dropout": cfg["dropout"], "lora_target_modules": "all-linear"}
            if args.model == "biot":
                bkw["fill_missing_channels"] = True
            prepared = prepare_backend(args.model, X=X[tr], backend="auto", n_outputs=2,
                                       device="auto", train_mode="lora", sfreq=200.0,
                                       ch_names=list(chn), backend_kwargs=bkw)
            backend = prepared.backend
            net = rfl._fit(backend, prepared.adapt(X[tr]), y[tr], cfg, "lp_ft")
            prob = net.predict_proba(rfl._phase_input(backend,
                                                      prepared.adapt(X[te])))[:, 1]
            del net, backend, prepared
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        oof_prob[te] = prob
        sc = pool_scores(prob, y[te], subj[te])
        folds.append(sc)
        print(f"  fold {k}: {sc}", flush=True)
    out = {"model": args.model, "mode": "scratch" if is_scratch else "lp_ft",
           "folds": folds}
    for tag, m in (("all", ~np.isnan(oof_prob)),
                   ("EC", (cond == "EC") & ~np.isnan(oof_prob)),
                   ("EO", (cond == "EO") & ~np.isnan(oof_prob))):
        out[tag] = pool_scores(oof_prob[m], y[m], subj[m])
        print(f"  {tag}: {out[tag]}", flush=True)
    (RES / f"ft_{args.model}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
