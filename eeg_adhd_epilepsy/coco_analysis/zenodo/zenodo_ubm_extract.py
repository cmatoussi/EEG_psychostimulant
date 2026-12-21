"""UBM (universal-brain-base) frozen-embedding extraction on the Zenodo cohort.

Mirrors zenodo_tslm_extract.py (MOIRAI/NeuroLM): feeds the Zenodo epochs.npz
(10 mapped channels, 200 Hz, 10-s epochs) through the home UBM extraction code
path (official processor on per-subject concatenated pseudo-raw, one 8-s
window per epoch, token-mean 768-d; <40 s recordings tiled), then runs the
exact same subject-level logreg probe + JSON schema as zenodo_models.py
--mode extract, so zenodo_leaderboard.py picks the row up automatically via
its extract_*.json glob.

Env: ep_ubm venv + arrow module, offline HF cache:
  module load python/3.12.4 arrow; source /home/mat/ep_ubm/bin/activate
  export HF_HOME=/home/mat/scratch/hf_cache HF_HUB_OFFLINE=1 \
         COCO_PIPE_PATH=/home/mat/projects/coco-pipe-integration
  python zenodo_ubm_extract.py
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/mat/projects/EEG_psychostimulant/eeg_adhd_epilepsy/coco_analysis")
sys.path.insert(0, str(Path(__file__).parent))

from zenodo_tslm_extract import grouped_eval  # noqa: E402

D = Path("/home/mat/scratch/results/zenodo_dataset")
RES = D / "results"


def main():
    import mne
    import extract_ubm_embeddings as ex

    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="base")
    ap.add_argument("--smoke", action="store_true", help="16-subject crash check")
    args = ap.parse_args()

    z = np.load(D / "data/epochs.npz", allow_pickle=True)
    X = z["X"].astype(np.float64)
    y = z["y"].astype(int)
    subj = z["subject"].astype(str)
    cond = z["condition"].astype(str)
    ch10 = [str(c) for c in z["ch_names"]]
    if args.smoke:
        keep = np.isin(subj, np.unique(subj)[:16])
        X, y, subj, cond = X[keep], y[keep], subj[keep], cond[keep]
    print(f"[ubm] zenodo data {X.shape} ch={ch10} "
          f"subjects={len(np.unique(subj))}", flush=True)

    proc, enc = ex.build_models(args.size, random_init=False)
    montage = mne.channels.make_standard_montage("standard_1020")

    # per-subject pseudo-raw, same recipe as the home cohort but with the
    # zenodo 10-channel montage subset (CH19 constant swapped per call)
    import torch
    embs = np.zeros((len(y), 768), np.float32)
    for s in np.unique(subj):
        m = subj == s
        cont = np.concatenate(list(X[m]), axis=1)
        min_len = int(40.0 * 200.0)
        if cont.shape[1] < min_len:
            cont = np.tile(cont, int(np.ceil(min_len / cont.shape[1])))
        info = mne.create_info(ch10, 200.0, "eeg")
        raw = mne.io.RawArray(cont, info, verbose="ERROR")
        raw.set_montage(montage, match_case=False)
        starts = [10.0 * k for k in range(int(m.sum()))]
        inputs = proc(raw, starts=starts, duration=8.0)
        with torch.no_grad():
            tokens = enc(**inputs)
        embs[m] = tokens.mean(dim=1).cpu().numpy().astype(np.float32)
    E = embs
    print(f"[ubm] embeddings {E.shape}", flush=True)

    RES.mkdir(exist_ok=True)
    if not args.smoke:
        np.savez_compressed(D / "data/zenodo_ubm_embeddings.npz",
                            E=E, y=y, subject=subj, condition=cond)

    out = {"model": "ubm", "mode": "extract"}
    for tag, m in (("all", np.ones(len(E), bool)),
                   ("EC", cond == "EC"), ("EO", cond == "EO")):
        df = pd.DataFrame(E[m])
        df["s"] = subj[m]
        T = df.groupby("s").mean()
        ys = pd.Series(y[m], index=subj[m]).groupby(level=0).first()
        out[tag] = grouped_eval(T.to_numpy(), ys.loc[T.index].to_numpy(),
                                T.index.to_numpy())
        print(f"  {tag}: {out[tag]}", flush=True)
    if not args.smoke:
        (RES / "extract_ubm.json").write_text(json.dumps(out, indent=2))
        print("--> wrote extract_ubm.json", flush=True)


if __name__ == "__main__":
    main()
