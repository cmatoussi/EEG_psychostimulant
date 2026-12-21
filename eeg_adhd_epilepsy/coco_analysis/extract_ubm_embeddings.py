"""Universal Brain Model (Meta, universal-brain) embedding extraction.

UBM (Banville et al., 2026) is a multimodal brain foundation model (EEG, MEG,
iEEG, fMRI, fNIRS); we use the EEG pathway of the released `base` checkpoint
(85M-parameter encoder, 768-d tokens, weights CC BY-NC 4.0).

Faithful-input integration (mirrors the MOIRAI/NeuroLM pattern): the official
`load_processor` applies the model's own pretraining preprocessing (0.1-75 Hz
bandpass, 50/60 Hz notches, robust per-channel scaling, MNI channel positions
from the montage) - all near-no-ops on our already 1-45 Hz filtered epochs
except the scaling. Because its 33-s highpass FIR cannot run on a 10-s
segment, each subject's epochs are concatenated into one continuous pseudo-raw
and one 8-s window is requested at each epoch onset (the model's native window
is 8 s; the last 2 s of each 10-s epoch are unused). Token means (768-d) are
the per-epoch embeddings.

Runs in the dedicated ep_ubm venv (python 3.12 + arrow module), NOT ep2/ep3:
    module load python/3.12.4 arrow
    source /home/mat/ep_ubm/bin/activate
    export COCO_PIPE_PATH=/home/mat/projects/coco-pipe-integration
    export HF_HOME=/home/mat/scratch/hf_cache HF_HUB_OFFLINE=1
    python extract_ubm_embeddings.py --condition EO_baseline --shard 0 --nshards 8

Shards write ubm_{cond}_epoch_embeddings_part{k}.csv; run --merge afterwards
to produce the final CSV + meta sidecar + quick logreg probe.
--random-init resets encoder parameters (torch seed 0, corrected-era twin
convention) for the pretraining ablation; files are named
ubm_random_encoder_*.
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
OUT_DEFAULT = "/home/mat/scratch/results/extraceted_embeddings_files/ubm"
EPOCH_S = 10.0
WINDOW_S = float(os.environ.get("UBM_WINDOW_S", "8.0"))


def build_models(size: str, random_init: bool):
    import torch
    from universal_brain import load_encoder, load_processor
    proc = load_processor(size, device="eeg")
    enc = load_encoder(size, device="eeg", progress=False)
    if random_init:
        torch.manual_seed(0)   # corrected-era random-twin convention
        n = 0
        for m in enc.modules():
            if hasattr(m, "reset_parameters") and callable(m.reset_parameters):
                m.reset_parameters(); n += 1
        print(f"  UBM RANDOM-INIT (pretraining ablation): reset {n} modules",
              flush=True)
    for p in enc.parameters():
        p.requires_grad = False
    return proc, enc


def subject_windows(proc, X_subj: np.ndarray, ch_names, montage,
                    window_s=None):
    """One processor call for a subject: concatenate their epochs
    (n_epochs, n_ch, 2000) into a continuous pseudo-raw and take one window_s
    window at each epoch onset. The single place the recording-level
    preprocessing workaround lives (home + zenodo, extraction + FT all route
    through here).

    UBM's 0.1 Hz highpass needs a 33 s FIR: recordings <40 s are tiled first.
    Exact repetition leaves each channel's median/IQR (their robust scaling)
    unchanged; windows are still taken only at the real epoch offsets.

    Returns the processor inputs dict (x, channel_positions, ...)."""
    import mne
    window_s = WINDOW_S if window_s is None else window_s
    cont = np.concatenate(list(np.asarray(X_subj, dtype=np.float64)), axis=1)
    min_len = int(40.0 * 200.0)
    if cont.shape[1] < min_len:
        reps = int(np.ceil(min_len / cont.shape[1]))
        cont = np.tile(cont, reps)
    info = mne.create_info(list(ch_names), 200.0, "eeg")
    raw = mne.io.RawArray(cont, info, verbose="ERROR")
    raw.set_montage(montage, match_case=False)
    starts = [EPOCH_S * k for k in range(len(X_subj))]
    return proc(raw, starts=starts, duration=window_s)


def embed_subject(proc, enc, X_subj: np.ndarray, montage, ch_names=CH19) -> np.ndarray:
    """X_subj (n_epochs, n_ch, 2000) -> (n_epochs, 768) token means."""
    import torch
    inputs = subject_windows(proc, X_subj, ch_names, montage)
    with torch.no_grad():
        tokens = enc(**inputs)
    return tokens.mean(dim=1).cpu().numpy().astype(np.float32)


def main():
    import mne
    import run_analysis as ra

    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True)
    ap.add_argument("--size", default="base")
    ap.add_argument("--label-csv", default=None)
    ap.add_argument("--out-dir", default=OUT_DEFAULT)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true",
                    help="merge part files, write final CSV + meta + probe")
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    args.label_csv = ra.resolve_label_csv(args.condition, args.label_csv)
    cond = args.condition
    tag = "ubm_random_encoder" if args.random_init else "ubm"
    # each tag gets its own folder (matches moirai/neurolm_random_encoder layout)
    out = Path(args.out_dir)
    if out == Path(OUT_DEFAULT) and args.random_init:
        out = out.parent / "ubm_random_encoder"
    out.mkdir(parents=True, exist_ok=True)

    if args.merge:
        parts = sorted(out.glob(f"{tag}_{cond}_epoch_embeddings_part*.csv"))
        df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        csv = out / f"{tag}_{cond}_epoch_embeddings.csv"
        df.to_csv(csv, index=False)
        meta = {"model": f"facebook/universal-brain-{args.size}",
                "random_init": bool(args.random_init), "condition": cond,
                "label_csv": args.label_csv, "sfreq": 200.0,
                "window_s": WINDOW_S, "pool": "token_mean",
                "n_rows": int(len(df)),
                "n_dims": int(sum(c.startswith("embedding_") for c in df.columns)),
                "n_parts": len(parts)}
        (out / f"{tag}_{cond}_epoch_embeddings_meta.json").write_text(
            json.dumps(meta, indent=2))
        print(f"--> merged {len(parts)} parts -> {csv} ({len(df)} rows)", flush=True)
        _probe_quick(df)
        return

    config = {"paths": {"data_root": "/home/mat/projects/rrg-kjerbi/shared/"
                        "eeg-adhdh-epilepsy/BIDS/derivatives/preproc/"},
              "signal": {"sfreq": 200.0, "conditions": [cond],
                         "epoch_desc": "base", "ch_names": CH19}}
    label_df = ra.normalize_label_df(pd.read_csv(args.label_csv))
    if args.smoke:
        label_df = ra.smoke_subset(label_df)
    X, y, groups = ra.load_eeg_epochs(config, label_df)
    groups = np.asarray(groups).astype(str)
    subjects = np.unique(groups)
    mine = subjects[args.shard::args.nshards]
    print(f"[{tag}/{cond}] shard {args.shard}/{args.nshards}: "
          f"{len(mine)}/{len(subjects)} subjects, X {X.shape}", flush=True)

    proc, enc = build_models(args.size, args.random_init)
    montage = mne.channels.make_standard_montage("standard_1020")
    rows, done = [], 0
    for s in mine:
        m = groups == s
        t0 = time.time()
        E = embed_subject(proc, enc, X[m], montage)
        df = pd.DataFrame(E, columns=[f"embedding_{i}" for i in range(E.shape[1])])
        df.insert(0, "study_id", s)
        df.insert(1, "epilepsy", y[m].astype(int))
        rows.append(df)
        done += 1
        print(f"  {s}: {E.shape[0]} epochs in {time.time()-t0:.0f}s "
              f"({done}/{len(mine)})", flush=True)
    part = out / f"{tag}_{cond}_epoch_embeddings_part{args.shard}.csv"
    pd.concat(rows, ignore_index=True).to_csv(part, index=False)
    print(f"--> wrote {part}", flush=True)


def _probe_quick(df: pd.DataFrame):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    emb = [c for c in df.columns if c.startswith("embedding_")]
    g = df.groupby("study_id")
    Xs = g[emb].mean().to_numpy()
    ys = g["epilepsy"].first().to_numpy().astype(int)
    ss = g["epilepsy"].first().index.to_numpy()
    skf = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    bas, aucs = [], []
    for tr, te in skf.split(Xs, ys, ss):
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=3000, class_weight="balanced"))
        clf.fit(Xs[tr], ys[tr])
        bas.append(balanced_accuracy_score(ys[te], clf.predict(Xs[te])))
        aucs.append(roc_auc_score(ys[te], clf.predict_proba(Xs[te])[:, 1]))
    print(f"subject-level logreg probe: bacc={np.mean(bas):.3f}±{np.std(bas, ddof=1):.3f} "
          f"auc={np.mean(aucs):.3f} (n={len(ys)})", flush=True)


if __name__ == "__main__":
    main()
