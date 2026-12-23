"""Connectivity honesty battery + the two pre-declared probes, both tasks, EO
primary (EC reported alongside).

Battery: (1) n_epochs confound scan -- max |spearman| of any connectivity
feature with epoch_count; (2) power-confound scan -- canonical correlation
proxy: max and median |spearman| between connectivity aggregates and band
powers. Probes (fixed logreg, StratifiedGroupKFold(5, seed 42), subject
pooled): connectivity-only (pairs table), handcrafted-only, handcrafted +
connectivity; paired swap-permutation for the added-value test.
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

CONN = "/home/mat/scratch/handcrafted_features/connectivity"
HC = "/home/mat/scratch/handcrafted_features/sensor_subject_features.csv"
rng = np.random.default_rng(0)

def norm_ids(s):
    s = pd.Series(s).astype(str)
    return s.map(lambda v: str(int(v)) if v.isdigit() else v)

def load(cond):
    agg = pd.read_csv(f"{CONN}/connectivity_subject_features_{cond}_baseline.csv")
    pr = pd.read_csv(f"{CONN}/connectivity_subject_pairs_{cond}_baseline.csv")
    hc = pd.read_csv(HC, low_memory=False)
    hc = hc[hc.condition == f"{cond}_baseline"].drop_duplicates("study_id")
    for d in (agg, pr, hc):
        d["study_id"] = norm_ids(d["study_id"])
    return agg, pr, hc

def probe(X, y, groups, n_perm=0):
    skf = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    oof = np.full(len(y), np.nan)
    for tr, te in skf.split(X, y, groups):
        clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            LogisticRegression(max_iter=3000, class_weight="balanced"))
        clf.fit(X[tr], y[tr]); oof[te] = clf.predict_proba(X[te])[:, 1]
    b = balanced_accuracy_score(y, (oof >= .5).astype(int))
    a = roc_auc_score(y, oof)
    pv = None
    if n_perm:
        pred = (oof >= .5).astype(int); cnt = 0
        for _ in range(n_perm):
            if balanced_accuracy_score(rng.permutation(y), pred) >= b - 1e-12:
                cnt += 1
        pv = (cnt + 1) / (n_perm + 1)
    return b, a, oof, pv

def paired_perm(y, pa, pb, n_perm=5000):
    obs = balanced_accuracy_score(y, (pb>=.5).astype(int)) - balanced_accuracy_score(y, (pa>=.5).astype(int))
    cnt = 0
    for _ in range(n_perm):
        sw = rng.random(len(y)) < .5
        qa = np.where(sw, pb, pa); qb = np.where(sw, pa, pb)
        d = balanced_accuracy_score(y, (qb>=.5).astype(int)) - balanced_accuracy_score(y, (qa>=.5).astype(int))
        if abs(d) >= abs(obs) - 1e-12: cnt += 1
    return obs, (cnt + 1) / (n_perm + 1)

for cond in ("EO", "EC"):
    agg, pr, hc = load(cond)
    cf = [c for c in agg.columns if c not in ("study_id","condition","epoch_count")]
    # battery 1: n_epochs confound
    r_ep = [abs(spearmanr(agg[c], agg["epoch_count"]).statistic) for c in cf]
    print(f"[{cond}] n_epochs confound: max|rho|={max(r_ep):.2f} "
          f"median={np.median(r_ep):.2f} (features >0.3: {int(np.sum(np.array(r_ep)>0.3))}/{len(cf)})")
    # battery 2: power confound
    m = agg.merge(hc, on="study_id", suffixes=("", "_hc"))
    pw = [c for c in hc.columns if c.startswith("band_")]
    sub = rng.choice(pw, 60, replace=False)
    rows = []
    for c in [c for c in cf if c.endswith("_global")]:
        rows.append(max(abs(spearmanr(m[c], m[p]).statistic) for p in sub))
    print(f"[{cond}] power confound (globals vs 60 power feats): "
          f"max|rho|={max(rows):.2f} median={np.median(rows):.2f}")
    for task, lab_csv, target in (("epilepsy", f"/home/mat/scratch/labels_earliest_{cond}.csv", "epilepsy"),
                                  ("asm", f"/home/mat/scratch/labels_asm_{cond}.csv", "asm_resistant")):
        lab = pd.read_csv(lab_csv); lab["study_id"] = norm_ids(lab["study_id"])
        lab = lab.set_index("study_id")
        d = pr.merge(hc, on="study_id", suffixes=("", "_hc"))
        d = d[d.study_id.isin(lab.index)]
        y = lab.loc[d.study_id, target].astype(int).to_numpy()
        g = d.study_id.to_numpy()
        pcols = [c for c in pr.columns if c not in ("study_id","condition")]
        hcols = [c for c in hc.columns if "ch-" in c]
        Xc = d[pcols].to_numpy(np.float32)
        Xh = d[hcols].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
        bc, ac, oc, pc_ = probe(Xc, y, g, n_perm=2000)
        bh_, ah, oh, _ = probe(Xh, y, g)
        bb, ab_, ob_, _ = probe(np.column_stack([Xh, Xc]), y, g)
        dlt, pp = paired_perm(y, oh, ob_)
        print(f"[{cond}/{task}] conn-only bacc={bc:.3f} auc={ac:.3f} (perm p={pc_:.4f}) | "
              f"hc={bh_:.3f}/{ah:.3f} | hc+conn={bb:.3f}/{ab_:.3f} | added delta={dlt:+.3f} p={pp:.4f}",
              flush=True)
