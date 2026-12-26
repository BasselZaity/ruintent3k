from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import core
from bootstrap_intervals import SCENARIOS, cell_probabilities
from human_noise import NOISE

AUDITS, HUMAN, DOUBLE, KNOWN = 400, 100, 50, 400


def joint_probabilities(p, e0, e1):
    out = np.zeros((len(p), 2, 2, 2))
    for i, (wrong, flag) in enumerate(((1, 1), (1, 0), (0, 1), (0, 0))):
        miss = e1 if wrong else e0
        for flip, share in ((0, 1 - miss), (1, miss)):
            says = wrong ^ flip
            other = miss if flip == 0 else 1 - miss
            out[:, says, flag, 1] += p[:, i] * share * other
            out[:, says, flag, 0] += p[:, i] * share * (1 - other)
    return out.reshape(len(p), 8)


def human_only(e, h):
    mean = (e + 1) / (h + 2)
    return e / h, np.sqrt((mean - mean ** 2) / h)


def combined(a, b, c, rest, n, h):
    e, j, size = a + b, a + c, h + 2
    cov = a / size - (e + 1) / size * j / size
    q = (j + rest) / n
    var = q * (1 - q)
    lam = np.clip(cov / np.maximum(var, 1e-9) / (1 + h / (n - h)), 0, 1) * (var > 0)
    mean = (e + 1 - lam * j) / size
    second = (a * (1 - lam) ** 2 + (b + 1) + c * lam ** 2) / size
    est = lam * rest / (n - h) + e / h - lam * j / h
    return est, np.sqrt(lam ** 2 * var / (n - h) + np.maximum(second - mean ** 2, 0) / h)


def correct(est, se, p0, v0, p1, v1):
    scale = np.maximum(1 - p0 - p1, 0.1)
    r = np.clip((est - p0) / scale, 0, 1)
    return r, np.sqrt(se ** 2 + (1 - r) ** 2 * v0 + r ** 2 * v1) / scale


def one_split(table, weight, rng, reps):
    used = np.zeros(len(weight), bool)
    for g in ("inscope", *core.TIERS):
        idx = rng.permutation(np.flatnonzero((table["group"] == g) & (weight > 0)))
        used[idx[len(idx) // 2:]] = True
    p = cell_probabilities(table, weight, used)
    truth, flagged = (p[:, 0] + p[:, 1])[:, None], (p[:, 0] + p[:, 2])[:, None]
    shape, half, rows = (len(SCENARIOS), reps), KNOWN // 2, {}
    for noise, (e0, e1) in NOISE.items():
        q = joint_probabilities(p, e0, e1)[:, None, :]
        twice = rng.multinomial(DOUBLE, q, shape).reshape(*shape, 2, 2, 2)
        once = rng.multinomial(HUMAN - DOUBLE, q, shape).reshape(*shape, 2, 2, 2)
        lab = (twice + once).sum(-1)
        a, b, c = lab[..., 1, 1], lab[..., 1, 0], lab[..., 0, 1]
        rest = rng.binomial(AUDITS - HUMAN, flagged, shape)
        p0, p1 = (rng.binomial(half, e0, shape) + 0.5) / (half + 1), (rng.binomial(half, e1, shape) + 0.5) / (half + 1)
        d = np.minimum((twice[..., 1].sum((-1, -2)) + 0.5) / (DOUBLE + 1), 0.48)
        root = np.sqrt(1 - 2 * d)
        same, v_same = (1 - root) / 2, d * (1 - d) / DOUBLE / (4 * root ** 2)
        for name, (est, se) in {"human_only": human_only(a + b, HUMAN), "judge_plus_human": combined(a, b, c, rest, AUDITS, HUMAN)}.items():
            r2 = np.clip((est - same) / (1 - 2 * same), 0, 1)
            fixes = {"none": (np.clip(est, 0, 1), se),
                     "known_test": correct(est, se, p0, p0 * (1 - p0) / half, p1, p1 * (1 - p1) / half),
                     "double_labels": (r2, np.sqrt(se ** 2 + (1 - 2 * r2) ** 2 * v_same) / (1 - 2 * same))}
            for fix, (v, s) in fixes.items():
                gap = v - truth
                rows[name, fix, noise] = np.stack([gap.mean(1), (gap ** 2).mean(1), (np.abs(gap) <= 1.96 * s).mean(1)])
    return rows


def summary(tables, weight, seeds, splits, rng, reps):
    acc = {}
    for s in seeds:
        for _ in range(splits):
            for k, v in one_split(tables[s], weight, rng, reps).items():
                acc.setdefault(k, []).append(v)
    out = {}
    for k, v in acc.items():
        bias, mse, cover = np.mean(v, 0)
        for i, sc in enumerate(SCENARIOS):
            out[(*k, sc, "bias")], out[(*k, sc, "rmse")], out[(*k, sc, "coverage")] = 100 * bias[i], 100 * np.sqrt(mse[i]), 100 * cover[i]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--auditor", default="qwen3_14b")
    ap.add_argument("--auditor-file")
    ap.add_argument("--corrected-labels")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--rng", type=int, default=20261225)
    args = ap.parse_args()
    np.seterr(all="ignore")
    warnings.simplefilter("ignore", RuntimeWarning)
    repo = core.Repo(args.repo, corrections=args.corrected_labels)
    auditor = core.load_labels(args.auditor_file or Path(args.repo) / "results" / "e2e" / f"raw_labse_{args.auditor}.jsonl")
    tables = {s: core.build_table(repo, s, "fixed_0.8", "conformal_0.05", auditor, auditor) for s in core.SEEDS}
    group, rng = tables[core.SEEDS[0]]["group"], np.random.default_rng(args.rng)
    point = summary(tables, np.ones(len(group)), core.SEEDS, 200, rng, 500)
    draws = []
    for _ in range(args.draws):
        weight = np.zeros(len(group))
        for g in ("inscope", *core.TIERS):
            idx = np.flatnonzero(group == g)
            weight += np.bincount(rng.choice(idx, len(idx)), minlength=len(group))
        draws.append(summary(tables, weight, rng.choice(core.SEEDS, len(core.SEEDS)), 5, rng, 200))
    d = pd.DataFrame(draws)
    lo, hi = d.quantile(0.025), d.quantile(0.975)
    pd.DataFrame([(*k, v, lo[k], hi[k]) for k, v in point.items()],
                 columns=["estimator", "correction", "noise", "scenario", "measure", "value", "low", "high"]).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
