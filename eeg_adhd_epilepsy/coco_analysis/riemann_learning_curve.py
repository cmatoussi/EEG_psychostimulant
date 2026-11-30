"""Riemannian tangent-space learning curve (no pretraining, no deep learning).

Pipeline per subject: OAS-shrunk covariance per 10-s epoch -> arithmetic mean
covariance per subject (19x19 SPD) -> tangent-space projection (reference mean
fit on TRAINING subjects only) -> L2 logistic regression. The literature-
standard strong small-sample EEG baseline (Lotte 2018; MOABB benchmarks).

Same protocol as learning_curve_heads.py: StratifiedGroupKFold(5, seed 42) over
subjects, training pool subsampled (stratified label x sex x age_group), full
test folds, sizes {60,120,250,500,all} x 3 seeds. Output CSV matches the heads
CSV so the figure script can concatenate.

Usage: python riemann_learning_curve.py --out-csv .../learning_curves_riemann.csv
"""
from __future__ import annotations
import os, argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("COCO_PIPE_PATH", "/home/mat/projects/coco-pipe"))
sys.path.insert(0, str(Path(__file__).parent))
from run_analysis import load_eeg_epochs, normalize_label_df, resolve_label_csv  # noqa: E402
from scratch_learning_curve import stratified_subsample  # noqa: E402

from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score

SIZES = [60, 120, 250, 500, None]
SEEDS = [0, 1, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args()

    def norm(s):
        s = str(s)
        return str(int(s)) if s.isdigit() else s

    rows = []
    for cond in ("EC", "EO"):
        label_csv = resolve_label_csv(f"{cond}_baseline", None)
        label_df = normalize_label_df(pd.read_csv(label_csv))
        config = {"paths": {"data_root": "/home/mat/projects/rrg-kjerbi/shared/"
                            "eeg-adhdh-epilepsy/BIDS/derivatives/preproc/"},
                  "signal": {"sfreq": 200.0, "conditions": [f"{cond}_baseline"],
                             "epoch_desc": "base",
                             "ch_names": ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3",
                                          "C3", "Cz", "C4", "T4", "T5", "P3", "Pz", "P4",
                                          "T6", "O1", "O2"]}}
        X, y, groups = load_eeg_epochs(config, label_df)
        groups = np.asarray(groups).astype(str)
        print(f"[{cond}] epochs {X.shape}", flush=True)

        covs = Covariances(estimator="oas").transform(X.astype(np.float64))
        uniq = np.unique(groups)
        Cs = np.stack([covs[groups == g].mean(axis=0) for g in uniq])   # subject mean cov
        ys = np.array([int(y[groups == g][0]) for g in uniq])
        del X, covs

        meta = label_df.copy()
        meta["study_id"] = meta["study_id"].map(norm)
        meta = meta.set_index("study_id")
        strat_of = (meta["epilepsy"].astype(int).astype(str) + "_" +
                    meta["sex"].astype(str) + "_" + meta["age_group"].astype(str)).to_dict()
        strata_all = np.array([strat_of[norm(s)] for s in uniq])
        print(f"[{cond}] subjects {len(uniq)}", flush=True)

        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        for k, (tr, te) in enumerate(sgkf.split(Cs, ys, uniq)):
            for size in SIZES:
                for seed in (SEEDS if size is not None else [0]):
                    if size is None:
                        sel = tr
                    else:
                        if size >= len(tr):
                            continue
                        rng = np.random.default_rng(1000 * k + seed)
                        chosen = stratified_subsample(uniq[tr], strata_all[tr], size, rng)
                        sel = tr[np.isin(uniq[tr], chosen)]
                    clf = make_pipeline(
                        TangentSpace(metric="riemann"), StandardScaler(),
                        LogisticRegression(max_iter=3000, class_weight="balanced"))
                    clf.fit(Cs[sel], ys[sel])
                    ba = balanced_accuracy_score(ys[te], clf.predict(Cs[te]))
                    rows.append(dict(approach="riemannian", cond=cond,
                                     size=size or len(tr), full=(size is None),
                                     seed=seed, fold=k, bal_acc=ba, n_train=len(sel)))
            print(f"[{cond}] fold {k} done", flush=True)

    df = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(df.groupby(["cond", "size"])["bal_acc"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
