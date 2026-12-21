"""Dimensionality-reduction sweep v2 -- coco-pipe dim_reduction end to end.

One invocation = one (source, task, condition): build a subject-level
DataContainer per cohort and let coco_pipe do everything else -- fits
(run_fit_group; PCA sweeps are fitted once at max-n and sliced), structure
metrics (co-ranking trustworthiness/continuity/LCMC/MRRE), separability
evals (grouped logreg/RF balanced accuracy via run_eval), and the fit/eval
runs inventories the coco_pipe report modules read.

Runs on the dim-red era environment ONLY (ep3 venv + the coco-pipe-dimred
worktree, python>=3.12); deliberately imports nothing from the decoding-era
project modules (their import chain needs mne, which ep3 does not ship).
The cohort masks below are copies of run_embedding_cohorts.COHORT_GROUPS --
keep them in sync by eye, they are three lines each.

Usage:
  python run_dimred_v2.py --source labram --task epilepsy --condition EO \
      --out-root /home/mat/scratch/results/dim_reduction_v2 [--smoke]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from coco_pipe.io.structures import DataContainer
from coco_pipe.dim_reduction import (
    EVAL_RUN_KEY_FIELDS,
    FIT_RUN_KEY_FIELDS,
    build_fit_request,
    load_fit_artifact,
    run_eval,
    run_fit_group,
    update_runs,
    valid_component_sweep,
)

EMB_C = "/home/mat/scratch/results/embeddings_corrected"
# CBraMod & LUNA embeddings come from the braindecode-2.1 rerun
EMB_AB = "/home/mat/scratch/results/embeddings_ab_bd21"
BD21 = {"cbramod", "luna"}
EMB_TS = "/home/mat/scratch/results/extraceted_embeddings_files"
FEAT_HC = "/home/mat/scratch/handcrafted_features/sensor_subject_features.csv"
LABELS = "/home/mat/scratch/labels_earliest_{cond}.csv"
CORRECTED = {"cbramod", "luna", "reve", "biot", "labram", "eegpt"}

DIMS = [2, 3, 5, 10, 15, 20, 50]
REDUCERS = ["PCA", "Isomap", "UMAP"]
SEED = 42

# copies of run_embedding_cohorts.COHORT_GROUPS masks (see module docstring);
# age_0_4 and asd-only are omitted per the standing cohort rules.
COHORTS = {
    "all": lambda d: pd.Series(True, index=d.index),
    "female": lambda d: d.sex == "F",
    "male": lambda d: d.sex == "M",
    "age_5_8": lambda d: d.age_group == "5-8",
    "age_9_12": lambda d: d.age_group == "9-12",
    "age_13_18": lambda d: d.age_group == "13-18",
    "no_comorbidity": lambda d: (d.adhd == 0) & (d.autism == 0),
    "with_adhd": lambda d: (d.adhd == 1) & (d.autism == 0),
    "with_adhd_and_asd": lambda d: (d.adhd == 1) & (d.autism == 1),
}
ASM_COHORTS = ["all", "female", "male", "age_5_8", "age_9_12", "age_13_18"]


def norm_ids(s):
    s = s.astype(str)
    return s.map(lambda v: str(int(v)) if v.isdigit() else v)


def load_source(source, cond):
    """Subject-level (averaged-epochs) matrix + study ids for one source."""
    if source == "handcrafted":
        df = pd.read_csv(FEAT_HC, low_memory=False)
        df = df[df["condition"] == f"{cond}_baseline"].copy()
        df["study_id"] = norm_ids(df["study_id"])
        df = df.drop_duplicates("study_id")
        feats = [c for c in df.columns if "ch-" in c]
        X = df[feats].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
        return X, df["study_id"].to_numpy()
    base = EMB_AB if source in BD21 else (EMB_C if source in CORRECTED else f"{EMB_TS}/{source}")
    df = pd.read_csv(f"{base}/{source}_{cond}_baseline_epoch_embeddings.csv")
    idc = "study_id" if "study_id" in df.columns else "subject"
    df[idc] = norm_ids(df[idc])
    emb = [c for c in df.columns if c.startswith("embedding_")]
    g = df.groupby(idc)[emb].mean()
    return g.to_numpy(np.float64), g.index.to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--task", required=True, choices=["epilepsy", "asm"])
    ap.add_argument("--condition", required=True, choices=["EO", "EC"])
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--reducers", nargs="+", default=REDUCERS)
    ap.add_argument("--dims", nargs="+", type=int, default=DIMS)
    ap.add_argument("--smoke", action="store_true",
                    help="24 subjects, dims {2,5}, PCA only, all-cohort only")
    args = ap.parse_args()
    src, task, cond = args.source, args.task, args.condition
    out_root = Path(args.out_root) / task / src / cond
    out_root.mkdir(parents=True, exist_ok=True)

    lab = pd.read_csv(LABELS.format(cond=cond))
    lab["study_id"] = norm_ids(lab["study_id"])
    if task == "asm":
        lab = lab[(lab.epilepsy == 1) & (lab.asm == 1)
                  & lab.asm_resistant.notna()].copy()
        target_col = "asm_resistant"
        cohort_keys = ASM_COHORTS
    else:
        target_col = "epilepsy"
        cohort_keys = list(COHORTS)
    lab = lab.set_index("study_id")

    X, subj = load_source(src, cond)
    keep = np.isin(subj, lab.index)
    X, subj = X[keep], subj[keep]
    meta = lab.loc[subj]
    if args.smoke:
        sel = np.arange(len(subj))[:24]
        X, subj, meta = X[sel], subj[sel], meta.iloc[sel]
        args.dims, cohort_keys = [2, 5], ["all"]
        if args.reducers == REDUCERS:   # keep an explicit --reducers override
            args.reducers = ["PCA"]
    print(f"[{src}/{task}/{cond}] X {X.shape}", flush=True)

    input_signature = {
        "input_mode": "descriptors" if src == "handcrafted" else "embeddings",
        "representation": src,
        "analysis_mode": "subject_avg_epochs",
        "run_label": f"dimred_v2_{task}",
    }
    eval_spec = {
        "name": "diagnosis",
        "target_col": target_col,
        "group_col": "patient_group_id",
        "filters": [],
        "label_map": {},
        "sample_weight": "group",
    }
    fit_runs = out_root / "fit_runs.json"
    eval_runs = out_root / "eval_runs.json"

    for ckey in cohort_keys:
        mask = COHORTS[ckey](meta).to_numpy()
        if mask.sum() < 20 or meta.loc[mask, target_col].nunique() < 2:
            print(f"  {ckey}: skipped (n={int(mask.sum())})", flush=True)
            continue
        sub = meta.loc[mask]
        # median-impute + z-score per cohort before reduction (coco-pipe's
        # dim_reduction leaves NaN policy to the caller; this mirrors the
        # probe pipeline's input convention)
        Xc = StandardScaler().fit_transform(
            SimpleImputer(strategy="median").fit_transform(X[mask]))
        container = DataContainer(
            X=Xc, dims=("obs", "feature"), ids=subj[mask],
            coords={
                "subject": list(subj[mask]),
                target_col: sub[target_col].astype(int).astype(str).tolist(),
                "patient_group_id": sub["patient_group_id"].astype(str).tolist(),
                "sex": sub["sex"].astype(str).tolist(),
                "age_group": sub["age_group"].astype(str).tolist(),
            },
            meta={"source": src, "task": task, "condition": cond,
                  "cohort": ckey},
        )
        dims_valid = valid_component_sweep(container, args.dims)
        unit_spec = {"unit_type": "cohort", "unit_name": ckey,
                     "unit_key": f"{src}|{task}|{cond}|{ckey}"}
        for reducer in args.reducers:
            params = {"random_state": SEED} if reducer != "Isomap" else None
            requests = [
                build_fit_request(
                    container=container, scope=task, condition=cond,
                    unit_spec=unit_spec, reducer=reducer, n_components=n,
                    input_signature=input_signature, output_root=out_root,
                    subject_col="subject", reducer_params=params,
                    extra_payload={"cohort": ckey, "source": src},
                )
                for n in dims_valid
            ]
            records = run_fit_group(requests, errors="record")
            for rec in records:
                update_runs(fit_runs, rec, FIT_RUN_KEY_FIELDS)
                if rec.get("status") != "success":
                    print(f"  FIT FAILED {ckey}/{reducer}: "
                          f"{rec.get('error')}", flush=True)
                    continue
                art = load_fit_artifact(out_root / rec["artifact_path"],
                                        n_components=rec["n_components"])
                erec = run_eval(art, container, eval_spec, out_root,
                                errors="record")
                update_runs(eval_runs, erec, EVAL_RUN_KEY_FIELDS)
                if erec.get("status") != "success":
                    print(f"  EVAL FAILED {ckey}/{reducer}/"
                          f"{rec['n_components']}: {erec.get('error')}",
                          flush=True)
            print(f"  {ckey}/{reducer}: {len(records)} dims done", flush=True)
    print(f"wrote {fit_runs} / {eval_runs}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
