"""Final score table of the paper: our model and the no-loop ablation with the final sampler (test_scores_noise.csv),
Med-DDPM re-run with its own 226-step protocol (test_scores.csv).  Usage: python paper/merge_scores.py runs/paper"""
import sys
from pathlib import Path
import pandas as pd

d = Path(sys.argv[1])
noise = pd.read_csv(d / "test_scores_noise.csv")
iso = pd.read_csv(d / "test_scores.csv", encoding="utf-8-sig")
out = pd.concat([noise[noise.model != "meddpm"], iso[iso.model == "meddpm"]])
out.to_csv(d / "test_scores_final.csv", index=False)
print(out.groupby(["model", "steps"]).size())
