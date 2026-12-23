"""IESSEEG frozen-embedding probes (Phase 3): treatment-response prediction
(resistance-paper external validation) and IESS diagnosis (epilepsy-paper
bonus), using the dataset's OFFICIAL patient folds.

Protocol (fixed logreg head, matching the zenodo external tier):
  response : subject-mean of awake (primary) / sleep (secondary) embeddings
             from the selected segments of ONE visit (PRE primary, POST
             secondary); folds from splits/response_folds.csv; 28 vs 22.
  diagnosis: routine segments (PRE cases + controls), subject-mean;
             folds from splits/diagnosis_folds.csv; 50 vs 50.
Scores: subject-level balanced accuracy + AUC from pooled OOF predictions,
label-permutation p and empirical chance95 (n_perm=2000) -- mandatory at
n=50. Appends one row per cell to {root}/results/probe_results.csv.

Run per landed embedding file:
  python iess_probes.py --model biot --task response --subset selected_PRE
  python iess_probes.py --model biot --task diagnosis
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

rng = np.random.default_rng(42)
N_PERM = 2000


def subject_means(npz, cond=None, target="y_response"):
    E, s = npz["E"], npz["subject"].astype(str)
    y = npz[target].astype(int)
    m = np.ones(len(E), bool)
    if cond is not None:
        m = npz["sleep_awake"].astype(str) == cond
    df = pd.DataFrame(E[m])
    df["s"], df["y"] = s[m], y[m]
    g = df.groupby("s")
    return (g[df.columns[:-2]].mean().to_numpy(np.float32),
            g["y"].first().to_numpy(), g["y"].first().index.to_numpy())


def oof_probe(X, y, subj, folds_map):
    fold = np.array([folds_map[s] for s in subj])
    oof = np.full(len(y), np.nan)
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            LogisticRegression(max_iter=3000,
                                               class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    pred = (oof >= .5).astype(int)
    b = balanced_accuracy_score(y, pred)
    a = roc_auc_score(y, oof)
    null = np.array([balanced_accuracy_score(rng.permutation(y), pred)
                     for _ in range(N_PERM)])
    p = float((np.sum(null >= b - 1e-12) + 1) / (N_PERM + 1))
    return b, a, p, float(np.percentile(null, 95)), oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True, choices=["response", "diagnosis"])
    ap.add_argument("--subset", default="selected_PRE",
                    help="response task: selected_PRE or selected_POST")
    ap.add_argument("--root", default="/home/mat/scratch/iesseeg")
    args = ap.parse_args()
    root = Path(args.root)
    res_dir = root / "results"; res_dir.mkdir(exist_ok=True)
    out_csv = res_dir / "probe_results.csv"
    rows = []

    if args.task == "response":
        folds = pd.read_csv(root / "splits/response_folds.csv")
        fmap = dict(zip(folds.participant_id, folds.fold))
        z = np.load(root / f"embeddings/{args.model}_{args.subset}.npz",
                    allow_pickle=True)
        for cond in ("awake", "sleep"):
            X, y, subj = subject_means(z, cond=cond, target="y_response")
            keep = y >= 0
            X, y, subj = X[keep], y[keep], subj[keep]
            b, a, p, c95, _ = oof_probe(X, y, subj, fmap)
            rows.append(dict(task="response", model=args.model,
                             subset=args.subset, cond=cond, n=len(y),
                             bal_acc=round(b, 4), auc=round(a, 4), perm_p=p,
                             chance95=round(c95, 4)))
            print(rows[-1], flush=True)
    else:
        folds = pd.read_csv(root / "splits/diagnosis_folds.csv")
        fmap = dict(zip(folds.participant_id, folds.fold))
        Xs, ys, ss = [], [], []
        for sub in ("routine_PRE", "routine_CONTROL"):
            z = np.load(root / f"embeddings/{args.model}_{sub}.npz",
                        allow_pickle=True)
            X, y, subj = subject_means(z, cond=None, target="y_diagnosis")
            Xs.append(X); ys.append(y); ss.append(subj)
        X, y, subj = np.vstack(Xs), np.concatenate(ys), np.concatenate(ss)
        b, a, p, c95, _ = oof_probe(X, y, subj, fmap)
        rows.append(dict(task="diagnosis", model=args.model, subset="routine",
                         cond="rest", n=len(y), bal_acc=round(b, 4),
                         auc=round(a, 4), perm_p=p, chance95=round(c95, 4)))
        print(rows[-1], flush=True)

    df = pd.DataFrame(rows)
    if out_csv.exists():
        old = pd.read_csv(out_csv)
        key = ["task", "model", "subset", "cond"]
        old = old[~old.set_index(key).index.isin(df.set_index(key).index)]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(out_csv, index=False)
    print(f"--> {out_csv} now {len(df)} rows", flush=True)


if __name__ == "__main__":
    main()
