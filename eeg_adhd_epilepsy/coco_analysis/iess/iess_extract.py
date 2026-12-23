"""Frozen-embedding extraction of all nine models on the IESSEEG cohort.

One invocation = one (model, subset). Subsets are the prepared epoch files
(iess_prepare.py): selected_PRE (response task, primary), selected_POST
(response, secondary), routine_PRE + routine_CONTROL (diagnosis task).

Families (same code paths as the zenodo external validation):
  cbramod/luna/labram/eegpt/biot/reve : coco-pipe FoundationEmbeddingExtractor
      (cbramod/luna must run under the bd2.1 worktree via iess_ab_bd21.py)
  moirai/neurolm/ubm                  : zenodo_extract.EXTRACTORS (19-ch here;
      UBM concatenates each subject's epochs into a pseudo-raw across segment
      boundaries -- the same recording-level workaround as the home cohort)

Output: {root}/embeddings/{model}_{subset}.npz
  E (n,d) float32, subject, sleep_awake, y_response, y_diagnosis
CPU-friendly: all extractors fall back to CPU when no GPU is present.
"""
from __future__ import annotations
import os, sys, argparse
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ.get("COCO_PIPE_PATH",
                                  "/home/mat/projects/coco-pipe-integration"))
sys.path.insert(0, str(Path(__file__).parent.parent))          # coco_analysis
sys.path.insert(0, str(Path(__file__).parent.parent / "zenodo"))

BD = ("cbramod", "luna", "labram", "eegpt", "biot", "reve")
SUBSETS = ("selected_PRE", "selected_POST", "routine_PRE", "routine_CONTROL")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--subset", required=True, choices=SUBSETS)
    ap.add_argument("--root", default="/home/mat/scratch/iesseeg")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--smoke", action="store_true", help="4 subjects")
    args = ap.parse_args()
    root = Path(args.root)
    out = root / "embeddings"; out.mkdir(exist_ok=True)

    z = np.load(root / f"data/epochs_{args.subset}.npz", allow_pickle=True)
    X = z["X"]
    subj = z["subject"].astype(str)
    meta = {k: z[k] for k in ("sleep_awake", "y_response", "y_diagnosis")}
    ch = [str(c) for c in z["ch_names"]]
    if args.smoke:
        keep = np.isin(subj, np.unique(subj)[:4])
        X, subj = X[keep], subj[keep]
        meta = {k: v[keep] for k, v in meta.items()}
    print(f"[{args.model}/{args.subset}] X {X.shape}, "
          f"{len(np.unique(subj))} subjects", flush=True)

    if args.model in BD:
        from run_analysis import _prep_model_data
        from coco_pipe.decoding.foundation_models.extraction import (
            FoundationEmbeddingExtractor)
        from coco_pipe.decoding._specs import SignalMetadata
        sig = {"sfreq": 200.0, "ch_names": ch}
        # composite group key: survives LaBraM's within-group re-windowing
        # (concat happens within subject x sleep state, zenodo-style) and lets
        # every metadata field be recovered per output window
        gkey = np.array([f"{s}||{sa}||{yr}||{yd}" for s, sa, yr, yd in zip(
            subj, meta["sleep_awake"], meta["y_response"], meta["y_diagnosis"])])
        Xp, _, gp, chn = _prep_model_data(X.astype(np.float32),
                                          np.zeros(len(X), int), gkey,
                                          args.model, sig)
        gp = np.asarray(gp).astype(str)
        bkw = {"fill_missing_channels": True} if args.model == "biot" else None
        ext = FoundationEmbeddingExtractor(args.model, device="auto",
                                           batch_size=args.batch,
                                           backend_kwargs=bkw)
        res = ext.extract(Xp.astype(np.float32),
                          signal_metadata=SignalMetadata(sfreq=200.0,
                                                         ch_names=list(chn)))
        E = np.asarray(res.window_embeddings)
        if len(E) != len(gp):                  # extractor dropped windows
            widx = np.asarray(res.window_index).astype(int)
            gp = gp[widx]
            print(f"  kept {len(E)}/{len(widx)} windows", flush=True)
        parts = np.array([g.split("||") for g in gp])
        subj_out = parts[:, 0]
        meta_out = {"sleep_awake": parts[:, 1],
                    "y_response": parts[:, 2].astype(int),
                    "y_diagnosis": parts[:, 3].astype(int)}
    else:
        from zenodo_extract import EXTRACTORS
        E = EXTRACTORS[args.model](X, subj, ch, args.batch)
        subj_out, meta_out = subj, meta

    E = np.asarray(E, dtype=np.float32)
    assert len(E) == len(subj_out)
    tag = "_smoke" if args.smoke else ""
    np.savez_compressed(out / f"{args.model}_{args.subset}{tag}.npz",
                        E=E, subject=subj_out, **meta_out)
    print(f"--> wrote {args.model}_{args.subset}{tag}.npz  E {E.shape}", flush=True)


if __name__ == "__main__":
    main()
