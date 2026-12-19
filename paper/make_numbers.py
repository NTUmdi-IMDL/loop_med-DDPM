"""Writes numbers.tex for main.tex from tools/paper_eval.py outputs (test_scores.csv, bench.csv).
Baseline image metrics on the WMH test set come from the lab's evaluation table (same split, same evaluation code)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

scores, bench, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
BASE = {  # MAE, PSNR, SSIM, lesion MAE on the 110 WMH test cases
    "Med-DDPM": (0.1146, 25.5286, 0.7051, 0.2538),
    "cWDM": (0.1114, 25.7620, 0.7210, 0.2060),
    "AsynDiff": (0.1180, 25.2324, 0.6862, 0.2289),
}
s = pd.read_csv(scores)
b = pd.read_csv(bench)
b["key"] = b.model.str.split(" ").str[0]
B = b.set_index("key")

o5 = s[(s.model == "ours") & (s.steps == 5)]
seed = o5.groupby("seed")[["mae", "psnr", "ssim", "lesion_mae", "seconds", "peak_GiB"]].mean()
mean, sd = seed.mean(), seed.std(ddof=1)
nl = s[(s.model == "noloop") & (s.steps == 5)].groupby("seed")[["mae", "psnr", "ssim", "lesion_mae"]].mean()
steps = s[s.model == "ours"].groupby(["steps", "seed"])[["psnr", "lesion_mae", "ssim"]].mean().groupby("steps").mean()
med = s[s.model == "meddpm"]

cmd = {}
cmd["ParamsOurs"] = f"{B.loc['Ours', 'params_M']:.1f}"
cmd["LoopParams"] = "0.8"
cmd["PSNROurs"] = f"{mean.psnr:.2f}"
cmd["SSIMOurs"] = f"{mean.ssim:.3f}"
cmd["PSNRBestBase"] = f"{max(v[1] for v in BASE.values()):.2f}"
cmd["SSIMBestBase"] = f"{max(v[2] for v in BASE.values()):.3f}"
cmd["TimeOurs"] = f"{B.loc['Ours', 'sec_per_volume']:.2f}"
cmd["MemOurs"] = f"{B.loc['Ours', 'peak_GiB']:.1f}"
r_med = B.loc["Med-DDPM", "TFLOPs_per_volume"] / B.loc["Ours", "TFLOPs_per_volume"]
r_cw = B.loc["cWDM", "TFLOPs_per_volume"] / B.loc["Ours", "TFLOPs_per_volume"]
cmd["RatioMed"] = f"{r_med:.0f}"
cmd["RatioCwdm"] = f"{r_cw:.0f}"


def f(v, d, best):
    t = f"{v:.{d}f}"
    return f"\\textbf{{{t}}}" if best else t


rows = []
allv = {k: v for k, v in BASE.items()}
allv["Ours"] = (mean.mae, mean.psnr, mean.ssim, mean.lesion_mae)
best = [min(v[0] for v in allv.values()), max(v[1] for v in allv.values()),
        max(v[2] for v in allv.values()), min(v[3] for v in allv.values())]
cost = {"Med-DDPM": B.loc["Med-DDPM"], "cWDM": B.loc["cWDM"], "AsynDiff": None, "Ours": B.loc["Ours"]}
for name in ("Med-DDPM", "cWDM", "AsynDiff", "Ours"):
    v = allv[name]
    c = cost[name]
    if c is None:
        cc = "\\AsynCost"
    else:
        tf = c.TFLOPs_per_volume
        pmin = min(x.params_M for x in cost.values() if x is not None)
        pm = f"\\textbf{{{c.params_M:.1f}}}" if abs(c.params_M - pmin) < 0.05 else f"{c.params_M:.1f}"
        cc = f"{pm} & {int(c.NFE)} & {tf:,.0f} & {c.sec_per_volume:.1f}" if name != "Ours" else \
             f"{pm} & \\textbf{{{int(c.NFE)}}} & \\textbf{{{tf:.1f}}} & \\textbf{{{c.sec_per_volume:.2f}}}"
    cells = [f(v[0], 4, abs(v[0] - best[0]) < 5e-5), f(v[1], 2, abs(v[1] - best[1]) < 5e-3),
             f(v[2], 3, abs(v[2] - best[2]) < 5e-4), f(v[3], 3, abs(v[3] - best[3]) < 5e-4)]
    if name == "Ours":
        cells = [cells[0] + f"\\,$\\pm$\\,{sd.mae:.4f}", cells[1] + f"\\,$\\pm$\\,{sd.psnr:.2f}",
                 cells[2] + f"\\,$\\pm$\\,{sd.ssim:.4f}", cells[3] + f"\\,$\\pm$\\,{sd.lesion_mae:.3f}"]
    label = "Ours" if name == "Ours" else f"{name}~\\cite{{{dict(zip(('Med-DDPM','cWDM','AsynDiff'),('dorjsembe2024medddpm','friedrich2025cwdm','han2026asyndiff')))[name]}}}"
    rows.append(f"{label} & {cc} & " + " & ".join(cells) + " \\\\")
    if name == "AsynDiff":
        rows.append("\\midrule")
cmd["TableRows"] = "\n".join(rows)

# paired comparison with the re-run Med-DDPM (same protocol, same machine), per case
extra = ""
if len(med):
    m = med.set_index("case")
    o42 = o5[o5.seed == 42].set_index("case").loc[m.index]
    wp = wilcoxon(o42.psnr, m.psnr).pvalue
    wl = wilcoxon(o42.lesion_mae.dropna(), m.loc[o42.lesion_mae.dropna().index].lesion_mae).pvalue
    frac = (o42.psnr > m.psnr).mean() * 100
    cmd["MedRerunPSNR"] = f"{m.psnr.mean():.2f}"
    cmd["MedRerunLes"] = f"{m.lesion_mae.mean():.3f}"
    cmd["MedWinPct"] = f"{frac:.0f}"
    cmd["MedP"] = "p<0.001" if wp < 1e-3 else f"p={wp:.3f}"
    cmd["MedPles"] = "p<0.001" if wl < 1e-3 else f"p={wl:.3f}"
for k in ("psnr", "lesion_mae", "ssim"):
    for st in steps.index:
        cmd[f"Step{k.replace('_', '').title()}{['One','Five','Ten','TwentyFive'][[1,5,10,25].index(st)]}"] = \
            f"{steps.loc[st, k]:.{2 if k=='psnr' else 3}f}"
cmd["NoLoopPSNR"] = f"{nl.psnr.mean():.2f}" if len(nl) else "--"
cmd["SeedSD"] = f"{sd.psnr:.2f}"

with open(out, "w") as fh:
    for k, v in cmd.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print("\n".join(f"{k} = {v}" for k, v in cmd.items() if k != "TableRows"))
print(cmd["TableRows"])
