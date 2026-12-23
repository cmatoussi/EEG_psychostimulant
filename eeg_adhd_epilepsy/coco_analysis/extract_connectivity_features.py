"""Sensor-space functional connectivity features (wPLI + orthogonalized AEC)
for the handcrafted-feature family.

Measures (volume-conduction-robust by construction; raw coherence/PLV and
binarized graph metrics deliberately excluded):
  * wpli   : debiased wPLI^2 (Vinck 2011), estimated ONCE per subject across
             all their epochs (the measure is a consistency statistic over
             observations; per-epoch values are not defined). Multitaper.
  * aec    : pairwise-orthogonalized amplitude envelope correlation
             (Hipp 2012), computed per epoch then averaged -- matching the
             epoch-mean convention of every other handcrafted feature.
             Shipped raw (aec_) and Fisher-z (aec_z_), mirroring
             band_abs / band_log_abs.

Inputs are the SAME preprocessed 10-s epochs as the rest of the handcrafted
tree (load_eeg_epochs), which arrive average-referenced from preproc; bands
match the descriptor set (delta 1-4, theta 4-8, alpha 8-13, beta 13-30,
gamma 30-45 Hz).

Outputs ({out}/, house conventions: study_id + condition + sidecar json):
  connectivity_subject_features.csv : node strengths (19 ch) + global mean
      per band per measure -- the univariate/biomarker table (300 features).
  connectivity_subject_pairs.csv    : full 171-pair matrices per band for
      wpli and aec_z -- the multivariate probe table (1710 features).
  connectivity_epoch_aec.npz        : per-epoch AEC pairs (so medians /
      variability remain computable later without re-extraction);
      arrays: data (n_epochs_total, 855), study_id, epoch_idx, columns.

Run (CPU; ep2 + mne-connectivity):
  python extract_connectivity_features.py --condition EO_baseline \
      --out-dir /home/mat/scratch/handcrafted_features/connectivity
"""
from __future__ import annotations
import os, sys, json, argparse, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("COCO_PIPE_PATH",
                                  "/home/mat/projects/coco-pipe-integration"))
sys.path.insert(0, str(Path(__file__).parent))

CH19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz",
        "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
BANDS = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0),
         "beta": (13.0, 30.0), "gamma": (30.0, 45.0)}
SFREQ = 200.0
IU = np.triu_indices(len(CH19), k=1)   # 171 pairs, fixed order


def pair_names(prefix, band):
    return [f"{prefix}_{band}_{CH19[i]}-{CH19[j]}" for i, j in zip(*IU)]


def subject_connectivity(X_subj):
    """(n_ep, 19, 2000) -> dict of {measure: {band: dense sym (19,19)}} plus
    per-epoch AEC arrays {band: (n_ep, 171)}."""
    import mne
    from mne_connectivity import spectral_connectivity_epochs, envelope_correlation
    out = {"wpli": {}, "aec": {}}
    ep_aec = {}
    fmin = tuple(lo for lo, hi in BANDS.values())
    fmax = tuple(hi for lo, hi in BANDS.values())
    con = spectral_connectivity_epochs(X_subj, method="wpli2_debiased",
                                       sfreq=SFREQ, fmin=fmin, fmax=fmax,
                                       faverage=True, verbose="ERROR")
    W = con.get_data(output="dense")          # (19, 19, n_bands), lower tri
    for bi, band in enumerate(BANDS):
        m = W[:, :, bi]
        out["wpli"][band] = m + m.T
    for band, (lo, hi) in BANDS.items():
        Xf = mne.filter.filter_data(X_subj, SFREQ, lo, hi, verbose="ERROR")
        ec = envelope_correlation(Xf, orthogonalize="pairwise")
        E = ec.get_data(output="dense")       # (n_ep, 19, 19[, 1])
        if E.ndim == 4:
            E = E[..., 0]
        ep_aec[band] = E[:, IU[0], IU[1]].astype(np.float32)
        m = E.mean(axis=0)
        out["aec"][band] = m + m.T
    return out, ep_aec


def main():
    import run_analysis as ra
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True)
    ap.add_argument("--label-csv", default=None)
    ap.add_argument("--out-dir",
                    default="/home/mat/scratch/handcrafted_features/connectivity")
    ap.add_argument("--n-jobs", type=int, default=int(os.environ.get(
        "SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    label_csv = ra.resolve_label_csv(args.condition, args.label_csv)
    cond = args.condition
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    config = {"paths": {"data_root": "/home/mat/projects/rrg-kjerbi/shared/"
                        "eeg-adhdh-epilepsy/BIDS/derivatives/preproc/"},
              "signal": {"sfreq": SFREQ, "conditions": [cond],
                         "epoch_desc": "base", "ch_names": CH19}}
    label_df = ra.normalize_label_df(pd.read_csv(label_csv))
    if args.smoke:
        label_df = ra.smoke_subset(label_df)
    X, y, groups = ra.load_eeg_epochs(config, label_df)
    groups = np.asarray(groups).astype(str)
    subjects = np.unique(groups)
    print(f"[connectivity/{cond}] X {X.shape}, {len(subjects)} subjects, "
          f"n_jobs={args.n_jobs}", flush=True)

    from joblib import Parallel, delayed

    def one(s):
        m = groups == s
        mats, ep_aec = subject_connectivity(np.asarray(X[m], dtype=np.float64))
        row = {"study_id": s, "condition": cond, "epoch_count": int(m.sum())}
        pr = {"study_id": s, "condition": cond}
        eps = []
        for band in BANDS:
            for meas in ("wpli", "aec"):
                M = mats[meas][band]
                vals = M[IU]
                if meas == "aec":
                    z = np.arctanh(np.clip(vals, -0.999999, 0.999999))
                    row.update({f"aec_z_{band}_ch-{c}": float(
                        np.arctanh(np.clip(M[i], -0.999999, 0.999999)).sum() / 18)
                        for i, c in enumerate(CH19)})
                    row[f"aec_z_{band}_global"] = float(z.mean())
                    pr.update(dict(zip(pair_names("aec_z", band), z.astype(float))))
                row.update({f"{meas}_{band}_ch-{c}": float(M[i].sum() / 18)
                            for i, c in enumerate(CH19)})
                row[f"{meas}_{band}_global"] = float(vals.mean())
                if meas == "wpli":
                    pr.update(dict(zip(pair_names("wpli", band), vals.astype(float))))
            eps.append(ep_aec[band])
        E = np.concatenate(eps, axis=1)   # (n_ep, 855) in BANDS order
        return row, pr, (s, E)

    t0 = time.time()
    res = Parallel(n_jobs=args.n_jobs, verbose=5)(delayed(one)(s) for s in subjects)
    rows, pairs, eps = zip(*res)
    print(f"done in {time.time()-t0:.0f}s", flush=True)

    tag = "_smoke" if args.smoke else ""
    sub = pd.DataFrame(list(rows))
    sub.to_csv(out / f"connectivity_subject_features_{cond}{tag}.csv", index=False)
    (out / f"connectivity_subject_features_feature_columns{tag}.json").write_text(
        json.dumps([c for c in sub.columns
                    if c not in ("study_id", "condition", "epoch_count")], indent=1))
    pdf = pd.DataFrame(list(pairs))
    pdf.to_csv(out / f"connectivity_subject_pairs_{cond}{tag}.csv", index=False)
    (out / f"connectivity_subject_pairs_feature_columns{tag}.json").write_text(
        json.dumps([c for c in pdf.columns
                    if c not in ("study_id", "condition")], indent=1))
    ep_cols = [n for band in BANDS for n in pair_names("aec", band)]
    np.savez_compressed(
        out / f"connectivity_epoch_aec_{cond}{tag}.npz",
        data=np.concatenate([E for _, E in eps], axis=0),
        study_id=np.concatenate([np.full(len(E), s) for s, E in eps]),
        epoch_idx=np.concatenate([np.arange(len(E)) for _, E in eps]),
        columns=np.array(ep_cols))
    print(f"--> wrote {len(sub)} subjects x {sub.shape[1]-3} aggregate features, "
          f"{pdf.shape[1]-2} pair features to {out}", flush=True)


if __name__ == "__main__":
    main()
