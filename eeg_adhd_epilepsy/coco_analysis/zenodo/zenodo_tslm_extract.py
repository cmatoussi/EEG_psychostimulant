"""MOIRAI / NeuroLM frozen-embedding extraction on the Zenodo cohort.

Reuses the home TSLM extraction drivers (imported read-only from coco_analysis:
token packing + encoder forward are identical code paths) but feeds the Zenodo
epochs.npz (10 mapped channels, 200 Hz, 10-s epochs) instead of the BIDS tree,
then runs the exact same subject-level logreg probe + JSON schema as
zenodo_models.py --mode extract, so zenodo_leaderboard.py picks the models up
automatically.

Env (same as the home TSLM sweeps; the array runner activates /home/mat/ep):
  moirai : PYTHONPATH=coco-pipe:uni2ts/src:~/.local/... HF_HOME=hf_cache offline
  neurolm: PYTHONPATH=coco-pipe:NeuroLM offline
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/mat/projects/EEG_psychostimulant/eeg_adhd_epilepsy/coco_analysis")

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

D = Path("/home/mat/scratch/results/zenodo_dataset")
RES = D / "results"


def grouped_eval(Xs, ys, subj):
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    bas, aucs = [], []
    for tr, te in skf.split(Xs, ys, subj):
        clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            LogisticRegression(max_iter=3000, class_weight="balanced"))
        clf.fit(Xs[tr], ys[tr])
        bas.append(balanced_accuracy_score(ys[te], clf.predict(Xs[te])))
        aucs.append(roc_auc_score(ys[te], clf.predict_proba(Xs[te])[:, 1]))
    return dict(bal_acc=float(np.mean(bas)), bal_acc_sd=float(np.std(bas, ddof=1)),
                roc_auc=float(np.mean(aucs)), roc_auc_sd=float(np.std(aucs, ddof=1)),
                n=len(ys))


def extract_moirai(X, batch):
    import extract_moirai_embeddings as mx
    mx._install_shims()
    import torch
    from uni2ts.model.moirai.module import MoiraiModule
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = MoiraiModule.from_pretrained("Salesforce/moirai-1.0-R-small").to(dev).eval()
    for p in model.parameters():
        p.requires_grad = False
    max_patch = max(model.patch_sizes)
    embs = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            b = mx._pack_epochs(X[i:i + batch], mx.PATCH, max_patch)
            embs.append(mx._encode(model, b, dev))
    return np.concatenate(embs, 0)


def extract_neurolm(X, ch10, batch):
    import extract_neurolm_embeddings as nx
    import torch
    from dataset import standard_1020
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    names = [nx._NL.get(c, c).upper() for c in ch10]
    chan_idx = [standard_1020.index(c) for c in names]  # errors loudly if absent
    print(f"channel map -> NeuroLM indices: {dict(zip(ch10, chan_idx))}", flush=True)
    enc = nx._load_vq_encoder("/home/mat/scratch/neurolm_ckpt/checkpoints/VQ.pt", dev)
    toks, ich, itime = nx._epoch_tokens(X, chan_idx)
    ich_t = torch.as_tensor(ich, device=dev).unsqueeze(0)
    itime_t = torch.as_tensor(itime, device=dev).unsqueeze(0)
    embs = []
    with torch.no_grad():
        for i in range(0, len(toks), batch):
            xb = torch.as_tensor(toks[i:i + batch], dtype=torch.float32, device=dev)
            b = xb.shape[0]
            e = enc.forward_features(xb, input_chans=ich_t.expand(b, -1),
                                     input_times=itime_t.expand(b, -1))
            embs.append(e.float().cpu().numpy())
    return np.concatenate(embs, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["moirai", "neurolm"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--smoke", action="store_true", help="16-subject crash check")
    args = ap.parse_args()

    z = np.load(D / "data/epochs.npz", allow_pickle=True)
    X = z["X"].astype(np.float32)
    y = z["y"].astype(int)
    subj = z["subject"].astype(str)
    cond = z["condition"].astype(str)
    ch10 = [str(c) for c in z["ch_names"]]
    if args.smoke:
        keep = np.isin(subj, np.unique(subj)[:16])
        X, y, subj, cond = X[keep], y[keep], subj[keep], cond[keep]
    print(f"[{args.model}] zenodo data {X.shape} subjects={len(np.unique(subj))}",
          flush=True)

    E = (extract_moirai(X, args.batch) if args.model == "moirai"
         else extract_neurolm(X, ch10, args.batch))
    assert len(E) == len(y), (E.shape, len(y))
    print(f"[{args.model}] embeddings {E.shape}", flush=True)

    RES.mkdir(exist_ok=True)
    if not args.smoke:
        np.savez_compressed(D / f"data/zenodo_{args.model}_embeddings.npz",
                            E=E, y=y, subject=subj, condition=cond)

    out = {"model": args.model, "mode": "extract"}
    for tag, m in (("all", np.ones(len(E), bool)),
                   ("EC", cond == "EC"), ("EO", cond == "EO")):
        df = pd.DataFrame(E[m])
        df["s"] = subj[m]
        T = df.groupby("s").mean()
        ys = pd.Series(y[m], index=subj[m]).groupby(level=0).first()
        out[tag] = grouped_eval(T.to_numpy(), ys.loc[T.index].to_numpy(),
                                T.index.to_numpy())
        print(f"  {tag}: {out[tag]}", flush=True)
    if args.smoke:
        print("SMOKE OK -- results not written", flush=True)
        return
    (RES / f"extract_{args.model}.json").write_text(json.dumps(out, indent=2))
    print(f"wrote extract_{args.model}.json", flush=True)


if __name__ == "__main__":
    main()
