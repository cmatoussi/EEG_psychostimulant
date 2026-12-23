"""Resistance-vs-detection biomarker contrast: compare the univariate
handcrafted-feature effects (AUC-0.5, FDR) between the epilepsy-detection task
(biomarkers_{cond}.csv) and the drug-resistance task (asm_biomarkers_{cond}.csv)
on the shared feature set. EO primary.

Outputs: asm_vs_epi_biomarkers.png (effect-vs-effect scatter, family-colored)
         asm_vs_epi_biomarkers_summary.csv (overlap/direction stats)
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

C = "/home/mat/scratch/results/cosyne_figures/corrected"
OUT = f"{C}/asm"
plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 16})

rows = []
for cond in ("EO", "EC"):
    epi = pd.read_csv(f"{C}/biomarkers_{cond}.csv")
    asm = pd.read_csv(f"{OUT}/asm_biomarkers_{cond}.csv")
    m = epi.merge(asm, on="feature", suffixes=("_epi", "_asm"))
    m["e_epi"] = m["auc_epi"] - 0.5
    m["e_asm"] = m["auc_asm"] - 0.5
    sig_e = m["q_fdr_epi"] < 0.05
    sig_a = m["q_fdr_asm"] < 0.05
    both = sig_e & sig_a
    agree = (np.sign(m.loc[both, "e_epi"]) == np.sign(m.loc[both, "e_asm"])).mean() \
        if both.any() else np.nan
    rho, pv = spearmanr(m["e_epi"], m["e_asm"])
    rows.append(dict(cond=cond, n_features=len(m),
                     n_sig_epi=int(sig_e.sum()), n_sig_asm=int(sig_a.sum()),
                     n_sig_both=int(both.sum()),
                     jaccard=round(both.sum() / max((sig_e | sig_a).sum(), 1), 3),
                     direction_agreement_both=round(float(agree), 3),
                     spearman_rho=round(float(rho), 3), spearman_p=float(pv)))
    if cond == "EO":
        fam = m["family_epi"] if "family_epi" in m else m["family_asm"]
        fams = sorted(fam.unique())
        cmap = plt.cm.tab20(np.linspace(0, 1, len(fams)))
        fig, ax = plt.subplots(figsize=(8.5, 7.5))
        for fm, c_ in zip(fams, cmap):
            k = fam == fm
            ax.scatter(m.loc[k, "e_epi"], m.loc[k, "e_asm"], s=22, alpha=.65,
                       color=c_, label=fm.replace("band_abs_", "").replace("band_rel_", "rel "))
        ax.axhline(0, color="k", lw=1); ax.axvline(0, color="k", lw=1)
        ax.set_xlabel("Epilepsy-detection effect (AUC - 0.5)")
        ax.set_ylabel("Drug-resistance effect (AUC - 0.5)")
        ax.set_title(f"Feature effects across tasks (EO) -- rho={rho:.2f}")
        ax.legend(fontsize=9, ncol=2, frameon=False, loc="best")
        fig.tight_layout()
        fig.savefig(f"{OUT}/asm_vs_epi_biomarkers.png", dpi=200)
        plt.close(fig)

s = pd.DataFrame(rows)
s.to_csv(f"{OUT}/asm_vs_epi_biomarkers_summary.csv", index=False)
print(s.to_string(index=False))
