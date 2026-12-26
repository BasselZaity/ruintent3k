from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.titlelocation": "left", "axes.labelsize": 9,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400})
SCENARIOS = {"none": "No shift", "gen": "Generated\nOOS", "reddit": "Reddit\nOOS", "adv": "Adversarial\nOOS", "combined": "All OOS\ntiers"}
STRESS = {"silent": "Confident\nerrors*", "benign_lowconf": "Harmless:\nlow confidence*", "benign_oos": "Harmless:\nmore OOS*"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--rate", type=float, default=0.01)
    ap.add_argument("--n", type=int, default=400)
    args = ap.parse_args()
    root = Path(args.results)

    d = pd.read_csv(root / "exp2_detection.csv")
    names = {"none": "No shift", **{k: v for k, v in SCENARIOS.items() if k != "none"}, **STRESS}
    series = [("confidence", 0.0, "Mean confidence (free)", "#0072B2", "o"), ("oos_rate", 0.0, "Predicted-OOS rate (free)", "#56B4E9", "s"),
              ("audit_uniform", args.rate, f"LLM audit, {args.rate:.1%} of requests", "#D55E00", "D"),
              ("audit_perfect", args.rate, f"Error-free audit, {args.rate:.1%}", "#6B6B6B", "^")]
    fig, ax = plt.subplots(figsize=(7.2, 3.3), layout="constrained")
    for k, (mon, rate, label, color, marker) in enumerate(series):
        s = d[(d.monitor == mon) & (d.rate == rate)].set_index("scenario").reindex(names)
        ax.plot([i + (k - 1.5) * 0.16 for i in range(len(names))], s.alarm_anywhere * 100, marker, color=color, ms=5, label=label, clip_on=False)
    for i in range(1, len(names)):
        ax.axvline(i - 0.5, color="#DDDDDD", lw=0.6, zorder=0)
    ax.set_xticks(range(len(names)), names.values())
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set_ylim(-3, 103)
    ax.set_ylabel("Streams with an alarm (%)")
    fig.legend(loc="outside upper left", ncols=2)
    fig.savefig(root / "fig_detection.png")

    e = pd.read_csv(root / "exp3_estimation.csv")
    e = e[e.n == args.n]
    series = [("raw_judge", "Raw LLM audit", "#D55E00", "D"), ("sesp_inscope_calib", "Se/Sp correction, in-scope calibration", "#CC79A7", "v"),
              ("sesp_mixed_calib", "Se/Sp correction, shifted calibration", "#56B4E9", "s"), ("human_only", "Human labels only", "#6B6B6B", "^"),
              ("judge_plus_human", "LLM audit + human labels", "#0072B2", "o")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), layout="constrained")
    for k, (est, label, color, marker) in enumerate(series):
        s = e[e.estimator == est].set_index("scenario").reindex(SCENARIOS)
        x = [i + (k - 2) * 0.13 for i in range(len(SCENARIOS))]
        axes[0].plot(x, s.bias * 100, marker, color=color, ms=4.5, label=label)
        axes[1].plot(x, s.coverage * 100, marker, color=color, ms=4.5)
    axes[0].axhline(0, color="black", lw=0.7, zorder=0)
    axes[1].axhline(95, color="black", lw=0.7, ls="--", zorder=0)
    axes[0].set_ylabel("Bias (percentage points)")
    axes[1].set_ylabel("Coverage of 95% interval (%)")
    axes[1].set_ylim(-3, 104)
    for ax in axes:
        ax.set_xticks(range(len(SCENARIOS)), SCENARIOS.values())
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper left", ncols=2)
    fig.savefig(root / "fig_estimation.png")
    print(f"figures saved in {root.resolve()}")


if __name__ == "__main__":
    main()
