"""Extract corrected-convention embeddings for the braindecode-backend FMs.

Runs coco-pipe's FoundationEmbeddingExtractor (which applies each model's
authors' input convention: scaling, referencing, normalization, resampling,
montage construction) over the preprocessed epochs and writes one CSV per
model x condition in the same layout the probes read:

    {out}/{model}_{condition}_epoch_embeddings.csv
    columns: study_id, window_index, embedding_0..embedding_{d-1}

The original shared-drive embeddings were extracted before the upstream
input-convention fixes, so the six affected models (cbramod, labram, luna,
biot, reve, eegpt) must be recomputed from this driver. LaBraM gets the same
3000-sample windowing as the finetune driver (epochs are concatenated and
re-sliced per subject), so its rows are windows, not original epochs.

Usage:
    COCO_PIPE_PATH=.../coco-pipe-integration python extract_braindecode_embeddings.py \
        --model luna --condition EC_baseline \
        --label-csv /home/mat/scratch/labels_earliest_EC.csv \
        --out-dir /home/mat/scratch/results/embeddings_corrected
"""
from __future__ import annotations
import os, argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("COCO_PIPE_PATH", "/home/mat/projects/coco-pipe"))
sys.path.insert(0, str(Path(__file__).parent))
from run_analysis import (  # noqa: E402
    load_eeg_epochs, normalize_label_df, resolve_label_csv, _prep_model_data)


def main():
    from coco_pipe.decoding.foundation_models.extraction import FoundationEmbeddingExtractor
    from coco_pipe.decoding._specs import SignalMetadata

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--label-csv", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch", type=int, default=64,
                    help="forward batch size (lower for LaBraM's 3000-sample windows)")
    ap.add_argument("--smoke", action="store_true", help="10-subject crash check")
    ap.add_argument("--random-init", action="store_true",
                    help="architecture-only ablation: random weights (pretrained=False, "
                         "seed 0); outputs under {model}_random_encoder")
    args = ap.parse_args()
    args.label_csv = resolve_label_csv(args.condition, args.label_csv)
    cshort = args.condition.replace("_baseline", "")

    config = {"paths": {"data_root": "/home/mat/projects/rrg-kjerbi/shared/eeg-adhdh-epilepsy/"
                        "BIDS/derivatives/preproc/"},
              "signal": {"sfreq": 200.0, "conditions": [args.condition], "epoch_desc": "base",
                         "ch_names": ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3",
                                      "Cz", "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]}}
    label_df = normalize_label_df(pd.read_csv(args.label_csv))
    if args.smoke:
        from run_analysis import smoke_subset
        label_df = smoke_subset(label_df)
    X, y, groups = load_eeg_epochs(config, label_df)
    X, y, groups, ch_names = _prep_model_data(X, y, groups, args.model, config["signal"])
    print(f"[{args.model}/{cshort}] data {X.shape} subjects={len(np.unique(groups))}", flush=True)

    ekw = {}
    if args.random_init:
        ekw = {"pretrained": False, "seed": 0}
    extractor = FoundationEmbeddingExtractor(args.model, device="auto",
                                             batch_size=args.batch, **ekw)
    res = extractor.extract(
        X.astype(np.float32),
        signal_metadata=SignalMetadata(sfreq=float(config["signal"]["sfreq"]),
                                       ch_names=list(ch_names)))
    E = np.asarray(res.window_embeddings)
    assert E.shape[0] == len(groups), (E.shape, len(groups))
    print(f"  embeddings {E.shape}; convention: "
          f"{ {k: res.metadata.get(k) for k in ('input_scale','input_normalization','input_reference')} }",
          flush=True)

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(E, columns=[f"embedding_{i}" for i in range(E.shape[1])])
    df.insert(0, "study_id", groups)
    df.insert(1, "window_index", np.asarray(res.window_index))
    # full condition name (e.g. EC_baseline) -- the probes build the filename
    # from it, matching the shared-drive convention
    mname = f"{args.model}_random_encoder" if args.random_init else args.model
    f = out / f"{mname}_{args.condition}_epoch_embeddings.csv"
    df.to_csv(f, index=False)
    print(f"--> wrote {f} ({len(df)} rows)", flush=True)


if __name__ == "__main__":
    main()
