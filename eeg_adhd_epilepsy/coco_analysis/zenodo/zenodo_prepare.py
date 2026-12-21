"""Zenodo Guinea-Bissau/Nigeria EEG -> harmonized epochs for the pipeline.

Per subject: read Emotiv CSV (14ch @128Hz), keep the 10 channels mappable to our
10-20 set (F7,F3,F4,F8, T7->T3, T8->T4, P7->T5, P8->T6, O1,O2), demean,
bandpass 0.5-40 Hz, resample to 200 Hz, cut into 10-s epochs. Condition tags:
GB from the explicit Eyes.condition block string (3min + 2min); Nigeria from
first_condition with a half/half split (approximate -- flagged in provenance).
Output: /home/mat/scratch/results/zenodo_dataset/data/epochs.npz
  X (n,10,2000) float32, y (epilepsy 0/1), subject, country, condition (EC/EO)
"""
import gzip
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import butter, filtfilt, resample_poly

D = Path("/home/mat/scratch/results/zenodo_dataset/data")
SRC_CH = ["F7", "F3", "F4", "F8", "T7", "T8", "P7", "P8", "O1", "O2"]
OUT_CH = ["F7", "F3", "F4", "F8", "T3", "T4", "T5", "T6", "O1", "O2"]
FS_IN, FS_OUT, EPOCH_S = 128, 200, 10
b, a = butter(4, [0.5, 40], btype="band", fs=FS_IN)


def process(fp):
    df = pd.read_csv(fp, compression="gzip" if fp.suffix == ".gz" else None)
    sig = df[SRC_CH].to_numpy(float).T                   # (10, n)
    sig = sig - sig.mean(axis=1, keepdims=True)
    sig = filtfilt(b, a, sig, axis=1)
    sig = resample_poly(sig, FS_OUT, FS_IN, axis=1)
    return sig.astype(np.float32)


def epochs_with_cond(sig, blocks):
    """blocks: list of (cond, start_s, end_s) at FS_OUT; yield 10s epochs."""
    out, conds = [], []
    n = EPOCH_S * FS_OUT
    for cond, s0, s1 in blocks:
        seg = sig[:, int(s0 * FS_OUT):int(s1 * FS_OUT)]
        for k in range(seg.shape[1] // n):
            out.append(seg[:, k * n:(k + 1) * n])
            conds.append(cond)
    return out, conds


X, y, subj, country, condition = [], [], [], [], []

# ---------------- Guinea-Bissau ----------------
meta = pd.read_csv(D / "metadata_guineabissau.csv")
for r in meta.itertuples():
    fp = D / "gb/EEGs_Guinea-Bissau" / f"signal-{r._1}.csv.gz"
    if not fp.exists():
        continue
    try:
        sig = process(fp)
    except Exception as e:
        print(f"GB {r._1}: skip ({e})", flush=True)
        continue
    dur = sig.shape[1] / FS_OUT
    ec_first = str(r._3).startswith("closed")
    first, second = ("EC", "EO") if ec_first else ("EO", "EC")
    blocks = [(first, 0, min(180, dur)), (second, 180, dur)]
    ep, cs = epochs_with_cond(sig, blocks)
    lab = 1 if str(r.Group).lower().startswith("epilep") else 0
    for e, c in zip(ep, cs):
        X.append(e); y.append(lab); subj.append(f"GB{r._1}")
        country.append("GB"); condition.append(c)

# ---------------- Nigeria ----------------
meta = pd.read_csv(D / "metadata_nigeria.csv")
meta = meta[meta["session.id"] == 1]      # one session per subject
for r in meta.itertuples():
    fp = D / "ng/EEGs_Nigeria" / str(getattr(r, "csv_file", f"signal-{r._1}-1.csv.gz")
                                     ).replace("csv.file", "")
    fp = D / "ng/EEGs_Nigeria" / f"signal-{r._1}-1.csv.gz"
    if not fp.exists():
        continue
    try:
        sig = process(fp)
    except Exception as e:
        print(f"NG {r._1}: skip ({e})", flush=True)
        continue
    dur = sig.shape[1] / FS_OUT
    first = "EC" if str(r.first_condition).lower().startswith("c") else "EO"
    second = "EO" if first == "EC" else "EC"
    blocks = [(first, 0, dur / 2), (second, dur / 2, dur)]   # approximate halves
    ep, cs = epochs_with_cond(sig, blocks)
    lab = 1 if str(r.Group).lower().startswith("epilep") else 0
    for e, c in zip(ep, cs):
        X.append(e); y.append(lab); subj.append(f"NG{r._1}")
        country.append("NG"); condition.append(c)

X = np.stack(X); y = np.array(y); subj = np.array(subj)
country = np.array(country); condition = np.array(condition)
np.savez_compressed(D / "epochs.npz", X=X, y=y, subject=subj,
                    country=country, condition=condition,
                    ch_names=np.array(OUT_CH))
u, idx = np.unique(subj, return_index=True)
print(f"epochs {X.shape}; subjects {len(u)} "
      f"(epilepsy {int(y[idx].sum())}, control {int((1 - y[idx]).sum())}); "
      f"GB {int((country[idx] == 'GB').sum())}, NG {int((country[idx] == 'NG').sum())}; "
      f"cond counts {dict(zip(*np.unique(condition, return_counts=True)))}", flush=True)
print("wrote", D / "epochs.npz", flush=True)
