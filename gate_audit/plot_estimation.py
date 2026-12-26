from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SCENARIOS = {"none": "No shift", "gen": "Generated", "reddit": "Reddit", "adv": "Adversarial", "combined": "All OOS"}
SERIES = [("raw_judge", "Raw LLM audit", "#D55E00", "D"), ("sesp_inscope_calib", "Se/Sp, in-scope calib.", "#AA4499", "v"),
          ("sesp_mixed_calib", "Se/Sp, OOS calib.", "#3B8FC6", "s"), ("human_only", "Simulated labels only", "#6B6B6B", "^"),
          ("judge_plus_human", "LLM + simulated labels", "#004080", "o")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intervals", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--audits", type=int, default=400)
    args = ap.parse_args()
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 600})
    d = pd.read_csv(args.intervals)
    d = d[d.audits == args.audits]
    fig, axes = plt.subplots(2, 1, figsize=(3.27, 3.2), sharex=True, layout="constrained")
    for ax, measure in zip(axes, ("bias", "coverage")):
        for k, (est, label, color, marker) in enumerate(SERIES):
            s = d[(d.estimator == est) & (d.measure == measure)].set_index("scenario").reindex(SCENARIOS)
            x = [i + (k - 2) * 0.15 for i in range(len(SCENARIOS))]
            ax.vlines(x, s.low, s.high, color=color, lw=1)
            ax.plot(x, s.value, marker, color=color, ms=4, mew=0, label=label, clip_on=False)
    axes[0].axhline(0, color="black", lw=0.6, zorder=0)
    axes[1].axhline(95, color="black", lw=0.6, ls="--", zorder=0)
    axes[0].set_ylabel("Bias (points)")
    axes[1].set_ylabel("Coverage (%)")
    axes[1].set_ylim(-6, 106)
    axes[1].set_xticks(range(len(SCENARIOS)), SCENARIOS.values())
    for ax, name in zip(axes, "ab"):
        ax.set_title(f"({name})", loc="left", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False)
    fig.savefig(args.out)


if __name__ == "__main__":
    main()
