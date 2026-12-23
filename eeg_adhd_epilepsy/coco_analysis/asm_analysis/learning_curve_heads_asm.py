"""Frozen learning curves for the DRUG-RESISTANCE task (asm_resistant within
the epilepsy+ASM cohort, n=610) -- the ASM twin of learning_curve_heads.py.

Protocol identical: StratifiedGroupKFold(5, seed 42) on subjects; per fold,
refit a fixed logistic head on a stratified subsample of the training subjects
(label x sex x age_group, rng 1000*fold + seed) of subject-level (averaged
epochs) embeddings and score the full test fold. Embedding era routing is
canonical per model: cbramod/luna from the braindecode-2.1 rerun, the other
four braindecode FMs from the corrected extraction, moirai/neurolm/ubm from
their own trees.

Output: asm/learning_curves_heads_asm.csv
(approach, cond, size, full, seed, fold, bal_acc, n_train).
Run (CPU): ep2 venv, python learning_curve_heads_asm.py
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score

OUT = "/home/mat/scratch/results/cosyne_figures/corrected/asm"
EMB_C = "/home/mat/scratch/results/embeddings_corrected"
EMB_AB = "/home/mat/scratch/results/embeddings_ab_bd21"
EMB_TS = "/home/mat/scratch/results/extraceted_embeddings_files"
FEAT_HC = "/home/mat/scratch/handcrafted_features/sensor_subject_features.csv"
BD21 = {"cbramod", "luna"}
CORRECTED = {"reve", "biot", "labram", "eegpt"}
TARGET = "asm_resistant"
SIZES = [60, 120, 250, 400, None]   # train pool is ~488/fold
SEEDS = [0, 1, 2]


def norm_ids(s):
    s = pd.Series(s).astype(str)
    return s.map(lambda v: str(int(v)) if v.isdigit() else v).to_numpy()


def load_subject_embeddings(model, cond):
    base = (EMB_AB if model in BD21 else
            EMB_C if model in CORRECTED else f"{EMB_TS}/{model}")
    df = pd.read_csv(f"{base}/{model}_{cond}_baseline_epoch_embeddings.csv")
    idc = "study_id" if "study_id" in df.columns else "subject"
    emb = [c for c in df.columns if c.startswith("embedding_")]
    df[idc] = norm_ids(df[idc])
    g = df.groupby(idc)[emb].mean()
    return g.values.astype(np.float32), g.index.to_numpy()


def load_handcrafted(cond):
    df = pd.read_csv(FEAT_HC, low_memory=False)
    df = df[df["condition"] == f"{cond}_baseline"].copy()
    feats = [c for c in df.columns if "ch-" in c]
    df["study_id"] = norm_ids(df["study_id"])
    df = df.drop_duplicates("study_id")
    return df[feats].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32), \
        df["study_id"].to_numpy()


def stratified_subsample(ids, strata, n_target, rng):
    ids = np.asarray(ids)
    out = []
    uniq, counts = np.unique(strata, return_counts=True)
    alloc = np.maximum(1, np.round(counts / counts.sum() * n_target)).astype(int)
    while alloc.sum() > n_target:
        alloc[np.argmax(alloc)] -= 1
    for s, k in zip(uniq, alloc):
        pool = ids[strata == s]
        k = min(k, len(pool))
        out.extend(rng.choice(pool, size=k, replace=False))
    return np.array(out)


def run(approach, X, subj, lab, rows, cond):
    lab = lab.set_index("study_id")
    keep = np.isin(subj, lab.index)
    X, subj = X[keep], subj[keep]
    y = lab.loc[subj, TARGET].astype(int).to_numpy()
    strata = (lab.loc[subj, TARGET].astype(str) + "_" +
              lab.loc[subj, "sex"].astype(str) + "_" +
              lab.loc[subj, "age_group"].astype(str)).to_numpy()
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for k, (tr, te) in enumerate(skf.split(X, y, subj)):
        for size in SIZES:
            for seed in (SEEDS if size is not None else [0]):
                if size is None:
                    sel = tr
                else:
                    if size >= len(tr):
                        continue
                    rng = np.random.default_rng(1000 * k + seed)
                    chosen = stratified_subsample(subj[tr], strata[tr], size, rng)
                    sel = tr[np.isin(subj[tr], chosen)]
                if len(np.unique(y[sel])) < 2:
                    continue
                clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                    LogisticRegression(max_iter=3000,
                                                       class_weight="balanced"))
                clf.fit(X[sel], y[sel])
                ba = balanced_accuracy_score(y[te], clf.predict(X[te]))
                rows.append(dict(approach=approach, cond=cond, size=size or len(tr),
                                 full=(size is None), seed=seed, fold=k, bal_acc=ba,
                                 n_train=len(sel)))


rows = []
for cond in ("EO", "EC"):
    lab = pd.read_csv(f"/home/mat/scratch/labels_asm_{cond}.csv")
    lab["study_id"] = norm_ids(lab["study_id"])
    for m in ["cbramod", "luna", "reve", "biot", "labram", "eegpt",
              "moirai", "neurolm", "ubm"]:
        try:
            X, subj = load_subject_embeddings(m, cond)
            run(m, X, subj, lab, rows, cond)
            print(f"{m} {cond} done", flush=True)
        except FileNotFoundError as e:
            print(f"{m} {cond} MISSING: {e}", flush=True)
    Xh, sh = load_handcrafted(cond)
    run("handcrafted", Xh, sh, lab, rows, cond)
    print(f"handcrafted {cond} done", flush=True)

df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/learning_curves_heads_asm.csv", index=False)
print(df[df.cond == 'EO'].groupby(["approach", "size"])["bal_acc"].mean()
      .round(3).to_string())
