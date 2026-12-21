"""Handcrafted-feature analyses on the Zenodo cohort + frozen transfer from ours.

One feature extractor for BOTH datasets (10 shared channels, identical code):
log10 band power (delta/theta/alpha/beta) + aperiodic offset/exponent from a
log-log linear fit (3-40 Hz), per epoch -> mean per subject(-condition).

Analyses:
 A. Within-Zenodo decoding: logreg, 5-fold grouped by subject (all / EC / EO),
    balanced accuracy + ROC-AUC. Also country-stratified sanity (GB vs NG).
 B. Biomarker replication: per-feature AUC on Zenodo vs our cohort
    (direction + magnitude for theta/offset).
 C. Frozen transfer: train logreg on OUR cohort (matched features), apply
    untouched to Zenodo (per condition where tags are reliable).
Outputs under /home/mat/scratch/results/zenodo_dataset/results/.
"""
import sys, os
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

D = Path("/home/mat/scratch/results/zenodo_dataset")
RES = D / "results"
RES.mkdir(exist_ok=True)
CH10 = ["F7", "F3", "F4", "F8", "T3", "T4", "T5", "T6", "O1", "O2"]
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
FS = 200


def features(X):
    """X (n,10,2000) -> (n, 10*6) [4 band logs + offset + exponent per channel]"""
    f, pxx = welch(X, fs=FS, nperseg=400, noverlap=200, axis=-1)
    pxx = np.maximum(pxx, 1e-12)
    cols, names = [], []
    for bname, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f < hi)
        cols.append(np.log10(pxx[:, :, m].mean(axis=-1)))
        names += [f"log_{bname}_{ch}" for ch in CH10]
    sel = (f >= 3) & (f <= 40)
    lf = np.log10(f[sel])
    lp = np.log10(pxx[:, :, sel])
    lf_c = lf - lf.mean()
    slope = (lp * lf_c).sum(-1) / (lf_c ** 2).sum()
    inter = lp.mean(-1) - slope * lf.mean()
    cols += [inter, -slope]
    names += [f"offset_{ch}" for ch in CH10] + [f"exponent_{ch}" for ch in CH10]
    # column order: feature-major blocks of 10 channels
    F = np.concatenate([c for c in cols], axis=1) if cols[0].ndim == 2 else None
    F = np.hstack(cols)
    return F.astype(np.float32), names


def subject_table(F, names, subj, y, cond=None, conds=None):
    df = pd.DataFrame(F, columns=names)
    df["subject"], df["y"] = subj, y
    if cond is not None:
        df = df[conds == cond]
    g = df.groupby("subject")
    T = g[names].mean()
    yy = g["y"].first().astype(int)
    return T.to_numpy(), yy.to_numpy(), T.index.to_numpy()


def cv_eval(X, y, groups):
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    bas, aucs = [], []
    for tr, te in skf.split(X, y, groups):
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=3000, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        bas.append(balanced_accuracy_score(y[te], clf.predict(X[te])))
        aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    return float(np.mean(bas)), float(np.std(bas, ddof=1)), \
        float(np.mean(aucs)), float(np.std(aucs, ddof=1))


# ================= Zenodo side =================
z = np.load(D / "data/epochs.npz", allow_pickle=True)
Fz, names = features(z["X"])
rows = []
for tag, cmask in (("all", None), ("EC", "EC"), ("EO", "EO")):
    Xs, ys, ss = subject_table(Fz, names, z["subject"], z["y"], cmask, z["condition"])
    ba, sd, auc, asd = cv_eval(Xs, ys, ss)
    rows.append(dict(analysis=f"within_zenodo_{tag}", n=len(ys),
                     bal_acc=ba, bal_acc_sd=sd, roc_auc=auc, roc_auc_sd=asd))
    print(f"within-Zenodo {tag}: bacc={ba:.3f}±{sd:.3f} auc={auc:.3f} (n={len(ys)})",
          flush=True)
# per-feature AUC (all-resting)
Xs, ys, ss = subject_table(Fz, names, z["subject"], z["y"])
zen_auc = {nm: roc_auc_score(ys, Xs[:, j]) for j, nm in enumerate(names)}

# ================= our side (matched features) =================
sys.path.insert(0, os.environ.get("COCO_PIPE_PATH", "/home/mat/projects/coco-pipe-integration"))
sys.path.insert(0, "/home/mat/projects/EEG_psychostimulant/eeg_adhd_epilepsy/coco_analysis")
import run_analysis as ra  # noqa: E402
CH19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz",
        "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
IDX10 = [CH19.index(c) for c in CH10]

ours = {}
for cond in ("EC", "EO"):
    label_df = ra.normalize_label_df(
        pd.read_csv(f"/home/mat/scratch/labels_earliest_{cond}.csv"))
    config = {"paths": {"data_root": "/home/mat/projects/rrg-kjerbi/shared/"
                        "eeg-adhdh-epilepsy/BIDS/derivatives/preproc/"},
              "signal": {"sfreq": 200.0, "conditions": [f"{cond}_baseline"],
                         "epoch_desc": "base", "ch_names": CH19}}
    Xo, yo, go = ra.load_eeg_epochs(config, label_df)
    Fo, _ = features(Xo[:, IDX10, :])
    Xs_o, ys_o, ss_o = subject_table(Fo, names, np.asarray(go).astype(str), yo)
    ours[cond] = (Xs_o, ys_o, ss_o)
    del Xo, Fo
    print(f"ours {cond}: {Xs_o.shape}", flush=True)

our_auc = {}
Xcat = np.vstack([ours["EC"][0], ours["EO"][0]])
ycat = np.concatenate([ours["EC"][1], ours["EO"][1]])
for j, nm in enumerate(names):
    our_auc[nm] = roc_auc_score(ycat, Xcat[:, j])

rep = pd.DataFrame({"feature": names,
                    "auc_ours": [our_auc[n] for n in names],
                    "auc_zenodo": [zen_auc[n] for n in names]})
rep["same_direction"] = np.sign(rep.auc_ours - .5) == np.sign(rep.auc_zenodo - .5)
rep.to_csv(RES / "biomarker_replication.csv", index=False)
th = rep[rep.feature.str.startswith("log_theta")]
of = rep[rep.feature.str.startswith("offset")]
r_all = np.corrcoef(rep.auc_ours, rep.auc_zenodo)[0, 1]
print(f"replication: all-feature AUC corr r={r_all:.2f}; "
      f"theta same-direction {int(th.same_direction.sum())}/10 "
      f"(ours {th.auc_ours.mean():.3f}, zenodo {th.auc_zenodo.mean():.3f}); "
      f"offset {int(of.same_direction.sum())}/10 "
      f"(ours {of.auc_ours.mean():.3f}, zenodo {of.auc_zenodo.mean():.3f})", flush=True)

# ================= frozen transfer =================
np.savez_compressed(RES / "feature_tables.npz",
                    names=np.array(names),
                    ours_EC_X=ours["EC"][0], ours_EC_y=ours["EC"][1],
                    ours_EO_X=ours["EO"][0], ours_EO_y=ours["EO"][1])
for cond in ("EC", "EO"):
    Xtr, ytr, _ = ours[cond]
    Xz, yz, _ = subject_table(Fz, names, z["subject"], z["y"], cond, z["condition"])
    # (a) fully frozen: scaler fit on OURS
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=3000, class_weight="balanced"))
    clf.fit(Xtr, ytr)
    ba = balanced_accuracy_score(yz, clf.predict(Xz))
    auc = roc_auc_score(yz, clf.predict_proba(Xz)[:, 1])
    rows.append(dict(analysis=f"frozen_transfer_{cond}", n=len(yz),
                     bal_acc=ba, bal_acc_sd=np.nan, roc_auc=auc, roc_auc_sd=np.nan))
    print(f"frozen transfer {cond}: bacc={ba:.3f} auc={auc:.3f}", flush=True)
    # (b) unsupervised domain calibration: per-dataset z-scoring, frozen weights
    sc_o, sc_z = StandardScaler().fit(Xtr), StandardScaler().fit(Xz)
    lr = LogisticRegression(max_iter=3000, class_weight="balanced")
    lr.fit(sc_o.transform(Xtr), ytr)
    p = lr.predict_proba(sc_z.transform(Xz))[:, 1]
    ba = balanced_accuracy_score(yz, (p >= 0.5).astype(int))
    auc = roc_auc_score(yz, p)
    rows.append(dict(analysis=f"calibrated_transfer_{cond}", n=len(yz),
                     bal_acc=ba, bal_acc_sd=np.nan, roc_auc=auc, roc_auc_sd=np.nan))
    print(f"calibrated transfer {cond}: bacc={ba:.3f} auc={auc:.3f}", flush=True)

pd.DataFrame(rows).to_csv(RES / "handcrafted_summary.csv", index=False)
print("wrote handcrafted_summary.csv + biomarker_replication.csv", flush=True)
