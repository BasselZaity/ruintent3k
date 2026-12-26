from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import core
from bootstrap_intervals import SCENARIOS, binomial_limits, cell_probabilities, combine

NOISE = {"0%": (0.0, 0.0), "5%": (0.05, 0.05), "10%": (0.10, 0.10), "20%": (0.20, 0.20), "observed": (0.028, 0.171)}


def majority(e):
    return 3 * e ** 2 - 2 * e ** 3


def flip(p, false_error, missed_error):
    a, b, c, d = p.T
    return np.stack([a * (1 - missed_error) + c * false_error, b * (1 - missed_error) + d * false_error,
                     c * (1 - false_error) + a * missed_error, d * (1 - false_error) + b * missed_error], 1)


def human_with_ppi_interval(human, h):
    mean = (human + 1) / (h + 2)
    half = 1.96 * np.sqrt((mean - mean ** 2) / h)
    return human / h, np.clip(human / h - half, 0, 1), np.clip(human / h + half, 0, 1)


def one_split(table, weight, rng, reps, sizes):
    used = np.zeros(len(weight), bool)
    for g in ("inscope", *core.TIERS):
        idx = rng.permutation(np.flatnonzero((table["group"] == g) & (weight > 0)))
        used[idx[len(idx) // 2:]] = True
    p = cell_probabilities(table, weight, used)
    truth = (p[:, 0] + p[:, 1])[:, None]
    flagged = (p[:, 0] + p[:, 2])[:, None]
    rows = {}
    for n in sizes:
        for name, (e0, e1) in NOISE.items():
            plans = {"single": (n // 4, e0, e1), "majority_same_labels": (n // 12, majority(e0), majority(e1)),
                     "majority_same_requests": (n // 4, majority(e0), majority(e1))}
            for plan, (h, f0, f1) in plans.items():
                lab = rng.multinomial(h, flip(p, f0, f1)[:, None, :], (len(SCENARIOS), reps))
                rest = rng.binomial(n - h, flagged, (len(SCENARIOS), reps))
                human = lab[..., 0] + lab[..., 1]
                for est, (v, lo, hi) in {"human_only": (human / h, *binomial_limits(human, h)),
                                         "human_only_ppi_interval": human_with_ppi_interval(human, h),
                                         "judge_plus_human": combine(lab, rest, n, h)}.items():
                    d = v - truth
                    rows[est, plan, name, n] = np.stack([d.mean(1), (d ** 2).mean(1), ((lo <= truth) & (truth <= hi)).mean(1), (hi - lo).mean(1)])
    return rows


def summary(tables, weight, seeds, splits, rng, reps, sizes):
    acc = {}
    for s in seeds:
        for _ in range(splits):
            for k, v in one_split(tables[s], weight, rng, reps, sizes).items():
                acc.setdefault(k, []).append(v)
    out = {}
    for k, v in acc.items():
        bias, mse, cover, width = np.mean(v, 0) * 100
        for i, sc in enumerate(SCENARIOS):
            out[(*k, sc, "bias")], out[(*k, sc, "rmse")] = bias[i], np.sqrt(mse[i] * 100)
            out[(*k, sc, "coverage")], out[(*k, sc, "width")] = cover[i], width[i]
    for k in [k for k in out if k[0] == "human_only" and k[-1] in ("bias", "coverage", "rmse")]:
        other = out[("judge_plus_human", *k[1:])]
        out[("gain" if k[-1] == "rmse" else "difference", *k[1:])] = 100 * (1 - other / out[k]) if k[-1] == "rmse" else other - out[k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--auditor", default="qwen3_14b")
    ap.add_argument("--auditor-file")
    ap.add_argument("--corrected-labels")
    ap.add_argument("--sizes", type=int, nargs="+", default=[400, 1000])
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--rng", type=int, default=20261225)
    args = ap.parse_args()
    np.seterr(all="ignore")
    warnings.simplefilter("ignore", RuntimeWarning)
    repo = core.Repo(args.repo, corrections=args.corrected_labels)
    auditor = core.load_labels(args.auditor_file or Path(args.repo) / "results" / "e2e" / f"raw_labse_{args.auditor}.jsonl")
    tables = {s: core.build_table(repo, s, "fixed_0.8", "conformal_0.05", auditor, auditor) for s in core.SEEDS}
    group, rng = tables[core.SEEDS[0]]["group"], np.random.default_rng(args.rng)
    point = summary(tables, np.ones(len(group)), core.SEEDS, 200, rng, 500, args.sizes)
    draws = []
    for _ in range(args.draws):
        weight = np.zeros(len(group))
        for g in ("inscope", *core.TIERS):
            idx = np.flatnonzero(group == g)
            weight += np.bincount(rng.choice(idx, len(idx)), minlength=len(group))
        draws.append(summary(tables, weight, rng.choice(core.SEEDS, len(core.SEEDS)), 5, rng, 200, args.sizes))
    d = pd.DataFrame(draws)
    lo, hi = d.quantile(0.025), d.quantile(0.975)
    pd.DataFrame([(*k, v, lo[k], hi[k]) for k, v in point.items()],
                 columns=["estimator", "labels_per_request", "noise", "audits", "scenario", "measure", "value", "low", "high"]).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
