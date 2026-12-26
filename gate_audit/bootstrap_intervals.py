from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import core
import monitors as mon

SCENARIOS = ["none", "gen", "reddit", "adv", "combined"]
SHIFTED = ["reddit", "adv", "combined"]
SIZES = [100, 200, 400, 1000]
CELLS = [(1, 1), (1, 0), (0, 1), (0, 0)]


def cell_probabilities(table, weight, stream, rho=0.3):
    code = np.where(table["E"], np.where(table["J"], 0, 1), np.where(table["J"], 2, 3))
    w = weight * stream * table["accept"]
    every = weight * stream
    share = {}
    for g in ("inscope", *core.TIERS):
        m = table["group"] == g
        share[g] = np.bincount(code[m], w[m], 4) / every[m].sum()
    extra = {"none": share["inscope"], **{g: share[g] for g in core.TIERS}, "combined": sum(share[g] for g in core.TIERS) / 3}
    out = []
    for s in SCENARIOS:
        p = (1 - rho) * share["inscope"] + rho * extra[s]
        out.append(p / p.sum())
    return np.array(out)


def calibration_counts(table, weight, calib, mask):
    w = weight * calib * table["accept"] * mask
    e, j = table["E"], table["J"]
    return (w * (e & j)).sum(), (w * e).sum(), (w * (~e & ~j)).sum(), (w * ~e).sum()


LIMITS = {}


def binomial_limits(x, n):
    if n not in LIMITS:
        LIMITS[n] = mon.jeffreys(np.arange(n + 1), n)
    return LIMITS[n][0][x], LIMITS[n][1][x]


def corrected(x, n, counts):
    tp, pos, tn, neg = counts
    se, sp = (tp + 0.5) / (pos + 1), (tn + 0.5) / (neg + 1)
    return np.clip((x / n + sp - 1) / (se + sp - 1), 0, 1) if se + sp - 1 > 0.05 else np.full(x.shape, np.nan)


def combine(lab, flags_rest, n, h):
    a, b, c, _ = np.moveaxis(lab, -1, 0)
    e, j = a + b, a + c
    size = h + 2
    cov = a / size - (e + 1) / size * j / size
    q = (j + flags_rest) / n
    var = q * (1 - q)
    lam = np.clip(cov / np.maximum(var, 1e-9) / (1 + h / (n - h)), 0, 1) * (var > 0)
    est = lam * flags_rest / (n - h) + e / h - lam * j / h
    mean = (e + 1 - lam * j) / size
    second = (a * (1 - lam) ** 2 + (b + 1) + c * lam ** 2) / size
    half = 1.96 * np.sqrt(lam ** 2 * var / (n - h) + np.maximum(second - mean ** 2, 0) / h)
    return np.clip(est, 0, 1), np.clip(est - half, 0, 1), np.clip(est + half, 0, 1)


def one_split(table, weight, rng, reps, reps_cover):
    calib = np.zeros(len(weight), bool)
    for g in ("inscope", *core.TIERS):
        idx = rng.permutation(np.flatnonzero((table["group"] == g) & (weight > 0)))
        calib[idx[: len(idx) // 2]] = True
    p = cell_probabilities(table, weight, ~calib)
    truth = (p[:, 0] + p[:, 1])[:, None]
    rows = {}
    known = calibration_counts(table, weight, calib, table["group"] == "inscope")
    mixed = calibration_counts(table, weight, calib, np.ones(len(weight), bool))
    for n in SIZES:
        h = n // 4
        lab = rng.multinomial(h, p[:, None, :], (len(SCENARIOS), reps))
        rest = rng.binomial(n - h, (p[:, 0] + p[:, 2])[:, None], (len(SCENARIOS), reps))
        x, human = lab[..., 0] + lab[..., 2] + rest, lab[..., 0] + lab[..., 1]
        est = {"raw_judge": (x / n, *binomial_limits(x, n)), "human_only": (human / h, *binomial_limits(human, h)),
               "judge_plus_human": combine(lab, rest, n, h)}
        if n == 400:
            sub = x[:, :reps_cover].ravel()
            for name, counts in (("sesp_inscope_calib", known), ("sesp_mixed_calib", mixed)):
                _, lo, hi = mon.rogan_gladen(sub, n, counts, rng, 200)
                est[name] = (corrected(x, n, counts), lo.reshape(len(SCENARIOS), -1), hi.reshape(len(SCENARIOS), -1))
        for name, (e, lo, hi) in est.items():
            d = e - truth
            rows[(name, n)] = np.stack([np.nanmean(d, 1) if not np.isnan(d).all() else np.full(len(d), np.nan),
                                        np.nanmean(d ** 2, 1) if not np.isnan(d).all() else np.full(len(d), np.nan),
                                        ((lo <= truth) & (truth <= hi)).mean(1)])
    return rows


def summary(tables, weight, seeds, splits, rng, reps, reps_cover):
    acc = {}
    for s in seeds:
        for _ in range(splits):
            for k, v in one_split(tables[s], weight, rng, reps, reps_cover).items():
                acc.setdefault(k, []).append(v)
    out = {}
    for (name, n), v in acc.items():
        bias, mse, cover = np.nanmean(np.array(v), 0)
        for i, sc in enumerate(SCENARIOS):
            out[(name, n, sc, "bias")] = bias[i] * 100
            out[(name, n, sc, "rmse")] = np.sqrt(mse[i]) * 100
            out[(name, n, sc, "coverage")] = cover[i] * 100
    for n in SIZES:
        for sc in SCENARIOS:
            out[("gain", n, sc, "percent")] = 100 * (1 - out[("judge_plus_human", n, sc, "rmse")] / out[("human_only", n, sc, "rmse")])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--auditor", default="qwen3_14b")
    ap.add_argument("--stage2", default="qwen2_5_32b")
    ap.add_argument("--auditor-file")
    ap.add_argument("--corrected-labels")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--keep")
    ap.add_argument("--rng", type=int, default=20261223)
    args = ap.parse_args()
    np.seterr(all="ignore")
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    repo = core.Repo(args.repo, corrections=args.corrected_labels)
    raw = Path(args.repo) / "results" / "e2e"
    auditor = core.load_labels(args.auditor_file or raw / f"raw_labse_{args.auditor}.jsonl")
    stage2 = core.load_labels(raw / f"raw_labse_{args.stage2}.jsonl")
    tables = {s: core.build_table(repo, s, "fixed_0.8", "conformal_0.05", auditor, stage2) for s in core.SEEDS}
    group, rng = tables[core.SEEDS[0]]["group"], np.random.default_rng(args.rng)
    point = summary(tables, np.ones(len(group)), core.SEEDS, 200, rng, 500, 20)
    draws = []
    for _ in range(args.draws):
        weight = np.zeros(len(group))
        for g in ("inscope", *core.TIERS):
            idx = np.flatnonzero(group == g)
            weight += np.bincount(rng.choice(idx, len(idx)), minlength=len(group))
        draws.append(summary(tables, weight, rng.choice(core.SEEDS, len(core.SEEDS)), 5, rng, 400, 6))
    d = pd.DataFrame(draws)
    lo, hi = d.quantile(0.025), d.quantile(0.975)
    if args.keep:
        flat = d.copy()
        flat.columns = ["|".join(map(str, c)) for c in flat.columns]
        flat.astype("float32").to_csv(args.keep, index=False, float_format="%.4f")
    pd.DataFrame([{"estimator": k[0], "audits": k[1], "scenario": k[2], "measure": k[3], "value": v, "low": lo[k], "high": hi[k]}
                  for k, v in point.items()]).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
