"""IESSEEG (Capur/IESSEEG, CC BY 4.0) -> harmonized epochs for the pipeline.

External validation cohort for treatment-response prediction (construct-level
analogue of ASM resistance): 50 infants with IESS (28 responders / 22
non-responders at ~6 weeks) + 50 controls. We use the clinician-selected
segments (2 awake + 2 sleep per long recording; PRE/POST/CONTROL) and the
simulated 30-min routine segments (PRE cases + controls) -- never the 3,172-h
long recordings.

Per recording: read EDF, keep our 19-channel 10-20 set (names arrive as
'EEG Fp1-Ref', z-electrodes uppercase -> mapped), average reference (home
preproc convention; all 19 channels present in every file), bandpass
0.5-40 Hz at native rate, resample to 200 Hz, cut non-overlapping 10-s
epochs, float32 volts.

Outputs (data/ under --root):
  epochs_selected_PRE.npz / _POST.npz / _CONTROL.npz, epochs_routine.npz
  each: X (n,19,2000), subject (participant_id), patient_id, recording_id,
  sleep_awake, y_response (-1 where n/a), y_diagnosis, ch_names.

Condition axis is sleep/awake (infants have no EO/EC protocol); awake is the
primary condition in all analyses, sleep secondary.

Run (CPU, ep2): python iess_prepare.py --root /home/mat/scratch/iesseeg
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CH19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz",
        "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
FS_OUT, EPOCH_S = 200.0, 10


def norm_ch(name):
    """'EEG Fp1-Ref' -> 'Fp1'; 'EEG FZ-Ref' -> 'Fz'; 'POL  T4' -> 'T4'.

    Some clinical exports route scalp electrodes through POL aux inputs
    ('POL O2', 'POL  T4'); stripping the prefix recovers them. The aux
    anterior-temporal pair T1/T2 ('POL TI'/'POL T2') normalizes to names
    outside CH19 and is therefore never picked."""
    n = " ".join(name.replace("EEG ", "").replace("POL ", "")
                 .replace("-Ref", "").replace("-REF", "").split())
    canon = {c.upper(): c for c in CH19}
    return canon.get(n.upper(), n)


def process_edf(fp):
    """EDF -> (n_epochs, 19, 2000) float32 at 200 Hz, avg-referenced."""
    import mne
    raw = mne.io.read_raw_edf(fp, preload=True, verbose="ERROR")
    mapping = {}
    for ch in raw.ch_names:
        n = norm_ch(ch)
        if n in CH19 and n not in mapping.values():
            mapping[ch] = n
    missing = [c for c in CH19 if c not in mapping.values()]
    if missing:
        raise ValueError(f"missing channels {missing}")
    raw.pick(list(mapping)).rename_channels(mapping)
    raw.reorder_channels(CH19)
    raw.set_channel_types({c: "eeg" for c in CH19})
    raw.set_eeg_reference("average", projection=False, verbose="ERROR")
    raw.filter(0.5, 40.0, verbose="ERROR")
    if raw.info["sfreq"] != FS_OUT:
        raw.resample(FS_OUT, verbose="ERROR")
    sig = raw.get_data(units="uV").astype(np.float32)   # microvolts
    # (coco-pipe backends and the zenodo npz convention expect uV)
    n = int(EPOCH_S * FS_OUT)
    k = sig.shape[1] // n
    return sig[:, :k * n].reshape(len(CH19), k, n).transpose(1, 0, 2)


def main():
    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/mat/scratch/iesseeg")
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--smoke", action="store_true", help="8 recordings only")
    args = ap.parse_args()
    root = Path(args.root)
    out = root / "data"; out.mkdir(exist_ok=True)

    rec = pd.read_csv(root / "recordings.tsv", sep="\t")
    rec = rec[rec.subset.isin(["clinician_selected", "simulated_routine"])].copy()
    if args.smoke:
        rec = rec.groupby(["subset", "visit"]).head(1)

    def one(r):
        fp = root / r.path
        try:
            X = process_edf(fp)
        except Exception as e:
            return ("FAIL", r.recording_id, str(e))
        return ("OK", r, X)

    res = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(one)(r) for r in rec.itertuples())
    fails = [x for x in res if x[0] == "FAIL"]
    for f in fails:
        print(f"SKIP {f[1]}: {f[2]}", flush=True)
    oks = [x for x in res if x[0] == "OK"]
    print(f"{len(oks)}/{len(rec)} recordings processed", flush=True)

    groupsets = {("clinician_selected", "PRE"): "epochs_selected_PRE",
                 ("clinician_selected", "POST"): "epochs_selected_POST",
                 ("clinician_selected", "CONTROL"): "epochs_selected_CONTROL",
                 ("simulated_routine", "PRE"): "epochs_routine_PRE",
                 ("simulated_routine", "CONTROL"): "epochs_routine_CONTROL"}
    for (subset, visit), name in groupsets.items():
        sel = [(r, X) for _, r, X in oks
               if r.subset == subset and r.visit == visit]
        if not sel:
            continue
        X = np.concatenate([x for _, x in sel], axis=0)
        reps = [len(x) for _, x in sel]
        meta = {
            "subject": np.repeat([r.participant_id for r, _ in sel], reps),
            "patient_id": np.repeat([r.patient_id for r, _ in sel], reps),
            "recording_id": np.repeat([r.recording_id for r, _ in sel], reps),
            "sleep_awake": np.repeat(
                [str(r.sleep_awake_label) for r, _ in sel], reps),
            "y_response": np.repeat(
                [int(r.treatment_response_label)
                 if pd.notna(r.treatment_response_label) else -1
                 for r, _ in sel], reps),
            "y_diagnosis": np.repeat(
                [int(r.patient_diagnosis_label) for r, _ in sel], reps),
        }
        tag = "_smoke" if args.smoke else ""
        np.savez_compressed(out / f"{name}{tag}.npz", X=X,
                            ch_names=np.array(CH19), **meta)
        print(f"{name}{tag}: X {X.shape}, "
              f"{len(np.unique(meta['subject']))} subjects", flush=True)


if __name__ == "__main__":
    main()
