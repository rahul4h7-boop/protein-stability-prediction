"""Rebuild the split-leakage figure from the saved results (no retraining)."""
import json

from run_experiments import fig_leakage

if __name__ == "__main__":
    fig_leakage(json.load(open("outputs/results.json")))
    print("wrote outputs/figures/fig3_split_leakage.png")
