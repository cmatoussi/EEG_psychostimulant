"""Clinical-prediction analyses for the drug-resistance paper (EO, subject
level), built on the saved out-of-fold predictions of the nested probes.

Four outputs:
  1. Calibration of the headline model (frozen UBM, nested logreg head):
     reliability curve (quantile bins), calibration slope/intercept
     (logistic recalibration), Brier score.        -> asm_calibration.png
  2. Decision-curve analysis: net benefit of acting on the model's
     predictions vs treat-all / treat-none across thresholds.
                                                   -> asm_decision_curve.png
  3. Severity gradient: predicted resistance probability vs current
     medication burden (number of ASMs at recording), Spearman.
                                                   -> asm_severity_gradient.png
  4. EEG-over-clinical incremental value: fixed logreg on (a) clinical
     covariates (age, sex, n_asm, adhd, autism), (b) UBM embeddings,
     (c) covariates + embeddings -- same StratifiedGroupKFold(5, seed 42),
     pooled OOF scores + paired subject-level swap-permutation tests.
                                                   -> asm_incremental_value.csv

Run (CPU, minutes): ep2 venv, python asm_clinical_analyses.py
"""
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, brier_score_loss

OUT = "/home/mat/scratch/results/cosyne_figures/corrected/asm"
PREDS = ("/home/mat/scratch/results/embedding_performance/asm_resistant/baseline/"
         "subject/avg_epochs/all/EO/preds_nested_ubm.pkl")
LABELS = "/home/mat/scratch/labels_asm_EO.csv"
EMB_UBM = ("/home/mat/scratch/results/extraceted_embeddings_files/ubm/"
           "ubm_EO_baseline_epoch_embeddings.csv")
ASM_COLS = ["LEV", "LTG", "LCS", "CLB", "CBZ", "VPA", "ETH", "TPM", "RUF",
            "BRV", "STP", "OXZ", "CBM", "other_asm"]
RNG = np.random.default_rng(42)
N_PERM = 10000
plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 16})


def norm_ids(s):
    s = pd.Series(s).astype(str)
    return s.map(lambda v: str(int(v)) if v.isdigit() else v)


def load_oof():
    """Pooled OOF (y, p, subject) from the nested UBM preds."""
    d = pickle.load(open(PREDS, "rb"))
    folds = d[("all", "logreg")]
    y = np.concatenate([f[0] for f in folds])
    p = np.concatenate([f[1] for f in folds]).astype(float)
    s = np.concatenate([f[2] for f in folds]).astype(str)
    return y, p, s


# ---------------- 1. calibration ----------------
def calibration(y, p):
    bins = pd.qcut(p, 10, duplicates="drop")
    df = pd.DataFrame({"y": y, "p": p, "b": bins}).groupby("b", observed=True)
    obs, pred = df["y"].mean().to_numpy(), df["p"].mean().to_numpy()
    n = df.size().to_numpy()
    eps = 1e-6
    logit = np.log(np.clip(p, eps, 1 - eps) / np.clip(1 - p, eps, 1 - eps))
    rec = LogisticRegression(C=1e6).fit(logit[:, None], y)
    slope, intercept = float(rec.coef_[0][0]), float(rec.intercept_[0])
    brier = brier_score_loss(y, p)
    fig, ax = plt.subplots(figsize=(7, 6.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="perfect")
    ax.plot(pred, obs, "o-", color="#7d3fbf", lw=2.5, ms=9, label="UBM (frozen)")
    for x_, y_, n_ in zip(pred, obs, n):
        ax.annotate(f"{n_}", (x_, y_), textcoords="offset points",
                    xytext=(0, 9), fontsize=10, color="gray", ha="center")
    ax.set_xlabel("Predicted probability of drug resistance")
    ax.set_ylabel("Observed fraction resistant")
    ax.set_title(f"Calibration -- slope {slope:.2f}, intercept {intercept:.2f}, "
                 f"Brier {brier:.3f}")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/asm_calibration.png", dpi=200)
    plt.close(fig)
    return slope, intercept, brier


# ---------------- 2. decision curve ----------------
def decision_curve(y, p):
    prev = y.mean()
    ts = np.linspace(0.05, 0.60, 56)
    def nb_model(t):
        flag = p >= t
        tp = np.mean(flag & (y == 1)); fp = np.mean(flag & (y == 0))
        return tp - fp * t / (1 - t)
    nb = np.array([nb_model(t) for t in ts])
    nb_all = prev - (1 - prev) * ts / (1 - ts)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot(ts, nb, color="#7d3fbf", lw=2.5, label="UBM (frozen)")
    ax.plot(ts, nb_all, color="gray", lw=2, ls="--", label="refer everyone")
    ax.axhline(0, color="k", lw=1.5, ls=":", label="refer no one")
    ax.set_xlabel("Decision threshold (risk at which you would refer)")
    ax.set_ylabel("Net benefit")
    ax.set_title("Decision-curve analysis (drug resistance, EO)")
    ax.set_ylim(min(-0.02, nb.min() - 0.02), max(nb.max(), prev) + 0.03)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/asm_decision_curve.png", dpi=200)
    plt.close(fig)
    better = ts[(nb > np.maximum(nb_all, 0)) & (nb > 0)]
    return (float(better.min()), float(better.max())) if len(better) else None


# ---------------- 3. severity gradient ----------------
def severity(y, p, s, lab):
    n_asm = lab.set_index("study_id")[ASM_COLS].fillna(0).astype(float).sum(axis=1)
    na = n_asm.reindex(s).to_numpy()
    ok = ~np.isnan(na)
    from scipy.stats import spearmanr
    rho, pv = spearmanr(na[ok], p[ok])
    fig, ax = plt.subplots(figsize=(7.5, 6))
    grp = pd.DataFrame({"n": na[ok].astype(int), "p": p[ok]})
    order = sorted(grp["n"].unique())
    ax.boxplot([grp.loc[grp.n == k, "p"] for k in order], tick_labels=[str(k) for k in order],
               showfliers=False, medianprops=dict(color="#7d3fbf", lw=2.5))
    for i, k in enumerate(order):
        v = grp.loc[grp.n == k, "p"]
        ax.scatter(np.full(len(v), i + 1) + RNG.uniform(-.12, .12, len(v)), v,
                   s=14, alpha=.35, color="#7d3fbf")
        ax.annotate(f"n={len(v)}", (i + 1, 1.02), ha="center", fontsize=11,
                    annotation_clip=False)
    ax.set_xlabel("Number of ASMs at recording")
    ax.set_ylabel("Predicted probability of resistance")
    ax.set_title(f"Severity gradient -- Spearman rho={rho:.2f}, p={pv:.1e}")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(f"{OUT}/asm_severity_gradient.png", dpi=200)
    plt.close(fig)
    return rho, pv, na


# ---------------- 4. incremental value ----------------
def pooled_scores(y, p):
    return (balanced_accuracy_score(y, (p >= .5).astype(int)),
            roc_auc_score(y, p))


def paired_perm(y, pa, pb, n_perm=N_PERM):
    """Swap-based paired permutation on pooled OOF preds: p-value for the
    observed |bacc_b - bacc_a| (and auc) under random within-subject swaps."""
    rng = np.random.default_rng(0)
    d_bacc = pooled_scores(y, pb)[0] - pooled_scores(y, pa)[0]
    d_auc = pooled_scores(y, pb)[1] - pooled_scores(y, pa)[1]
    cb = ca = 0
    for _ in range(n_perm):
        swap = rng.random(len(y)) < .5
        qa, qb = pa.copy(), pb.copy()
        qa[swap], qb[swap] = pb[swap], pa[swap]
        if abs(pooled_scores(y, qb)[0] - pooled_scores(y, qa)[0]) >= abs(d_bacc):
            cb += 1
        if abs(pooled_scores(y, qb)[1] - pooled_scores(y, qa)[1]) >= abs(d_auc):
            ca += 1
    return d_bacc, (cb + 1) / (n_perm + 1), d_auc, (ca + 1) / (n_perm + 1)


def incremental(lab):
    """EEG-over-clinical incremental value, stacked design: the EEG arm enters
    as the nested probe's OOF score (one feature, fold-aligned), so the fusion
    model isn't diluted by 768 raw dimensions. n_asm (medication count at
    recording) is reported but quasi-circular with the resistance definition
    (resistant = failed >=2 ASMs; cohort means 1.97 vs 1.26 drugs), so the
    demographics-only contrast is the clinically meaningful one."""
    y_o, p_o, s_o = load_oof()
    score = pd.Series(p_o, index=s_o)
    lab = lab.set_index("study_id")
    meta = lab.loc[score.index]
    y = meta["asm_resistant"].astype(int).to_numpy()
    groups = score.index.to_numpy()
    n_asm = meta[ASM_COLS].fillna(0).astype(float).sum(axis=1).to_numpy()
    demo = np.column_stack([meta["age"].astype(float).to_numpy(),
                            (meta["sex"].astype(str) == "M").astype(float),
                            meta["adhd"].fillna(0).astype(float),
                            meta["autism"].fillna(0).astype(float)])
    eegs = score.to_numpy()[:, None]
    arms = {"demo": demo,
            "demo+eeg": np.column_stack([demo, eegs]),
            "demo+nasm": np.column_stack([demo, n_asm]),
            "demo+nasm+eeg": np.column_stack([demo, n_asm[:, None], eegs])}

    oof = {a: np.full(len(y), np.nan) for a in arms}
    skf = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    for tr, te in skf.split(demo, y, groups):
        for a, X in arms.items():
            clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                LogisticRegression(max_iter=3000,
                                                   class_weight="balanced"))
            clf.fit(X[tr], y[tr])
            oof[a][te] = clf.predict_proba(X[te])[:, 1]

    rows = [dict(arm="eeg_alone(nested)",
                 bal_acc=round(pooled_scores(y, eegs[:, 0])[0], 3),
                 auc=round(pooled_scores(y, eegs[:, 0])[1], 3), n=len(y))]
    for a in arms:
        b, u = pooled_scores(y, oof[a])
        rows.append(dict(arm=a, bal_acc=round(b, 3), auc=round(u, 3), n=len(y)))
    res = pd.DataFrame(rows)
    for base, plus in (("demo", "demo+eeg"), ("demo+nasm", "demo+nasm+eeg")):
        db, pb_, da, pa_ = paired_perm(y, oof[base], oof[plus])
        res.loc[res.arm == plus, "d_bacc_vs_base"] = round(db, 3)
        res.loc[res.arm == plus, "p_bacc"] = round(pb_, 4)
        res.loc[res.arm == plus, "d_auc_vs_base"] = round(da, 3)
        res.loc[res.arm == plus, "p_auc"] = round(pa_, 4)
    res.to_csv(f"{OUT}/asm_incremental_value.csv", index=False)
    return res


def main():
    lab = pd.read_csv(LABELS)
    lab["study_id"] = norm_ids(lab["study_id"])
    y, p, s = load_oof()
    print(f"OOF: {len(y)} subjects, prevalence {y.mean():.3f}, "
          f"bacc {balanced_accuracy_score(y, (p >= .5).astype(int)):.3f}, "
          f"auc {roc_auc_score(y, p):.3f}", flush=True)
    sl, ic, br = calibration(y, p)
    print(f"calibration: slope {sl:.2f} intercept {ic:.2f} brier {br:.3f}", flush=True)
    rng_ = decision_curve(y, p)
    print(f"decision curve: model beats both defaults for thresholds "
          f"{rng_ if rng_ else 'NONE'}", flush=True)
    rho, pv, _ = severity(y, p, s, lab)
    print(f"severity: spearman rho {rho:.3f} p {pv:.2e}", flush=True)
    res = incremental(lab)
    print(res.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
