"""Permutation battery for the DRUG-RESISTANCE task on the nested-head
predictions -- the ASM twin of corrected_permutation_tests_nested.py, with
canonical era routing (cbramod/luna from the braindecode-2.1 rerun; the old
Q5 used their superseded corrected-era probes).

Families (10k permutations, BH-FDR within family, both conditions, EO primary):
  Q1 vs chance   : label permutation per approach (9 frozen + 9 lp_ft +
                   handcrafted + shallow CNN); writes empirical chance levels
  Q2 pairwise    : within-subject prediction-swap on delta bacc, all entries
  Q3 ft vs frozen: paired swap per model (lp_ft vs nested extraction)

Outputs (this dir): asm_permute_testing_nested.csv,
                    asm_chance_levels_nested.csv  (overwrites the stale one)
Run: ep2 venv, CPU job (~30-60 min).
"""
import pickle
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

OUT = "/home/mat/scratch/results/cosyne_figures/corrected/asm"
EP = "/home/mat/scratch/results/embedding_performance/asm_resistant"
HC = ("/home/mat/scratch/results/embedding_performance/hand_crafted/asm_newtree/"
      "runs/subject/avg_epochs/all")
FT_C = "/home/mat/scratch/results/ft_corrected/asm_resistant/epoch"
FT_AB = "/home/mat/scratch/results/ft_ab_bd21/asm_resistant/epoch"
FT_B = "/home/mat/scratch/results/clean_results/finetuning/asm_resistant/baseline/epoch"
BD21 = {"cbramod", "luna"}
CORR = {"reve", "biot", "labram", "eegpt"}
MODELS = ["cbramod", "luna", "reve", "biot", "labram", "eegpt",
          "moirai", "neurolm", "ubm"]
N_PERM = 10000
rng = np.random.default_rng(42)


def norm(s):
    s = str(s)
    return str(int(s)) if s.isdigit() else s


def _agg(folds):
    frames = [pd.DataFrame({"s": [norm(g) for g in gr], "p": p, "y": y})
              for y, p, gr in folds]
    agg = pd.concat(frames).groupby("s").mean()
    return agg["p"], agg["y"].round().astype(int)


def nested_preds(model, cond):
    if model == "handcrafted":
        f = f"{HC}/{cond}/preds_nested_handcrafted.pkl"
    else:
        era = "ab_bd21" if model in BD21 else "corrected" if model in CORR else "baseline"
        f = f"{EP}/{era}/subject/avg_epochs/all/{cond}/preds_nested_{model}.pkl"
    with open(f, "rb") as fh:
        d = pickle.load(fh)
    return _agg(d[("all", "logreg")])


def ft_preds(strat, model, cond):
    base = FT_AB if model in BD21 else FT_C if model in CORR else FT_B
    if model == "shallow":
        base = FT_C
    with open(f"{base}/{strat}/_preds/{model}_{cond}.pkl", "rb") as fh:
        return _agg(pickle.load(fh))


def bacc(prob, y):
    return balanced_accuracy_score(y, (prob >= 0.5).astype(int))


def bh(p):
    p = np.asarray(p, float); n = len(p); order = np.argsort(p)
    q = np.empty(n); prev = 1.0
    for rank, idx in enumerate(order[::-1]):
        prev = min(prev, p[idx] * n / (n - rank)); q[idx] = prev
    return q


def chance_perm(prob, y):
    pred = (prob >= 0.5).astype(int)
    obs = balanced_accuracy_score(y, pred)
    null = np.array([balanced_accuracy_score(rng.permutation(y), pred)
                     for _ in range(N_PERM)])
    return obs, float((np.sum(null >= obs - 1e-12) + 1) / (N_PERM + 1)), \
        float(np.percentile(null, 95)), float(null.std())


def paired_perm(pa, pb, y):
    obs = bacc(pa, y) - bacc(pb, y)
    n = len(y); cnt = 0
    for _ in range(N_PERM):
        sw = rng.random(n) < 0.5
        qa = np.where(sw, pb, pa); qb = np.where(sw, pa, pb)
        if abs(bacc(qa, y) - bacc(qb, y)) >= abs(obs) - 1e-12:
            cnt += 1
    return obs, (cnt + 1) / (N_PERM + 1)


P = {}
for cond in ("EO", "EC"):
    for m in MODELS + ["handcrafted"]:
        nm = "handcrafted" if m == "handcrafted" else f"{m}-extr"
        P[(nm, cond)] = nested_preds(m, cond)
    for m in MODELS:
        try:
            P[(f"{m}-lp_ft", cond)] = ft_preds("lp_ft", m, cond)
        except FileNotFoundError as e:
            print(f"missing ft {m} {cond}: {e}", flush=True)
    P[("shallow-scratch", cond)] = ft_preds("scratch", "shallow", cond)
print(f"prediction table: {len(P)} entries", flush=True)

rows, chance_rows = [], []
# Q1 vs chance
for (nm, cond), (p, y) in P.items():
    obs, pv, c95, nsd = chance_perm(p.to_numpy(), y.to_numpy())
    rows.append(dict(test="vs_chance", a=nm, b="chance", cond=cond,
                     bacc_a=round(obs, 4), bacc_b=0.5, delta=round(obs - .5, 4), p=pv))
    chance_rows.append(dict(approach=nm, cond=cond, n=len(y), observed=round(obs, 4),
                            chance95=round(c95, 4), null_sd=round(nsd, 4), p=pv))
    print(f"Q1 {nm} {cond}: bacc={obs:.3f} chance95={c95:.3f} p={pv:.4f}", flush=True)
pd.DataFrame(chance_rows).to_csv(f"{OUT}/asm_chance_levels_nested.csv", index=False)

# Q2 pairwise (per condition)
for cond in ("EO", "EC"):
    names = sorted({n for (n, c) in P if c == cond})
    for a, b in combinations(names, 2):
        (pa, ya), (pb, yb) = P[(a, cond)], P[(b, cond)]
        common = pa.index.intersection(pb.index)
        d, pv = paired_perm(pa.loc[common].to_numpy(), pb.loc[common].to_numpy(),
                            ya.loc[common].to_numpy())
        rows.append(dict(test="pairwise", a=a, b=b, cond=cond,
                         bacc_a=round(bacc(pa.loc[common].to_numpy(), ya.loc[common].to_numpy()), 4),
                         bacc_b=round(bacc(pb.loc[common].to_numpy(), yb.loc[common].to_numpy()), 4),
                         delta=round(d, 4), p=pv))
    print(f"Q2 {cond} done ({len(names)} entries)", flush=True)

# Q3 ft vs frozen per model
for cond in ("EO", "EC"):
    for m in MODELS:
        if (f"{m}-lp_ft", cond) not in P:
            continue
        (pf, yf), (pe, ye) = P[(f"{m}-lp_ft", cond)], P[(f"{m}-extr", cond)]
        common = pf.index.intersection(pe.index)
        d, pv = paired_perm(pf.loc[common].to_numpy(), pe.loc[common].to_numpy(),
                            yf.loc[common].to_numpy())
        rows.append(dict(test="ft_vs_frozen", a=f"{m}-lp_ft", b=f"{m}-extr", cond=cond,
                         bacc_a=round(bacc(pf.loc[common].to_numpy(), yf.loc[common].to_numpy()), 4),
                         bacc_b=round(bacc(pe.loc[common].to_numpy(), ye.loc[common].to_numpy()), 4),
                         delta=round(d, 4), p=pv))
        print(f"Q3 {m} {cond}: d={d:+.3f} p={pv:.4f}", flush=True)

df = pd.DataFrame(rows)
for t in df["test"].unique():
    m = df["test"] == t
    df.loc[m, "q_fdr"] = bh(df.loc[m, "p"].to_numpy())
df.to_csv(f"{OUT}/asm_permute_testing_nested.csv", index=False)
print(f"--> wrote asm_permute_testing_nested.csv ({len(df)} tests)", flush=True)
