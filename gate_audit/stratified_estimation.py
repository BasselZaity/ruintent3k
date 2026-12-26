from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import core

SCENARIOS = ["none", "reddit", "adv", "combined"]
E_CELL = np.tile([1.0, 1.0, 0.0, 0.0], 3)
J_CELL = np.tile([1.0, 0.0, 1.0, 0.0], 3)
STRATUM = np.repeat(np.arange(3), 4)


def cells(table, weight, rho):
    code = 4 * table["stratum"] + np.where(table["E"], np.where(table["J"], 0, 1), np.where(table["J"], 2, 3))
    share = {}
    for g in ("inscope", *core.TIERS):
        m = table["group"] == g
        share[g] = np.bincount(code[m], (weight * table["accept"])[m], 12) / weight[m].sum()
    extra = {"none": share["inscope"], "reddit": share["reddit"], "adv": share["adv"], "combined": sum(share[t] for t in core.TIERS) / 3}
    p = np.array([(1 - rho) * share["inscope"] + rho * extra[s] for s in SCENARIOS])
    return p / p.sum(1, keepdims=True)


def relative_rates(share, events, floor=0.25):
    free = np.sqrt(events)
    return floor + free * (1 - floor * share.sum()) / (share * free).sum()


def planned_rates(table, weight):
    m = (table["group"] == "inscope") & table["accept"]
    w = weight[m]
    share = np.bincount(table["stratum"][m], w, 3)
    flags = np.bincount(table["stratum"][m], w * table["J"][m], 3)
    return relative_rates(share / share.sum(), (flags + 0.5) / (share + 1))


def oracle_rates(p):
    share = np.array([p[STRATUM == s].sum() for s in range(3)])
    errors = np.array([(p * E_CELL)[STRATUM == s].sum() for s in range(3)])
    return relative_rates(share, (errors + 1e-4) / (share + 2e-4))


def wmean(counts, w, x):
    total = (counts * w).sum(-1)
    return (counts * w * x).sum(-1) / total


def interval(est, spread):
    half = 1.96 * np.sqrt(np.maximum(spread, 0))
    return np.clip(est, 0, 1), np.clip(est - half, 0, 1), np.clip(est + half, 0, 1)


def estimates(human, rest, w):
    n_h, n_r = (human * w).sum(-1), (rest * w).sum(-1)
    every = human + rest
    raw, base = wmean(every, w, J_CELL), wmean(human, w, E_CELL)
    size = human.sum(-1)
    ph, pr = n_h + 2 * n_h / size, n_r
    me = ((human * w * E_CELL).sum(-1) + n_h / size) / ph
    mj = (human * w * J_CELL).sum(-1) / ph
    pseudo = (n_h / size) ** 2
    sq = human * w ** 2
    de, dj = E_CELL - me[..., None], J_CELL - mj[..., None]
    see = (sq * de ** 2).sum(-1) + pseudo * ((1 - me) ** 2 + me ** 2)
    sej = (sq * de * dj).sum(-1) + pseudo * (-(1 - me) * mj + me * mj)
    sjj_h = (sq * dj ** 2).sum(-1) + pseudo * 2 * mj ** 2
    sjj_r = (rest * w ** 2 * (J_CELL - raw[..., None]) ** 2).sum(-1)
    lam = np.clip(sej / n_h ** 2 / np.maximum(sjj_h / n_h ** 2 + sjj_r / pr ** 2, 1e-12), 0, 1)
    combined = lam * wmean(rest, w, J_CELL) + base - lam * wmean(human, w, J_CELL)
    raw_spread = (every * w ** 2 * (J_CELL - raw[..., None]) ** 2).sum(-1) / (n_h + n_r) ** 2
    return {"raw": interval(raw, raw_spread), "human_only": interval(base, see / n_h ** 2),
            "judge_plus_human": interval(combined, (see - 2 * lam * sej + lam ** 2 * sjj_h) / n_h ** 2 + lam ** 2 * sjj_r / pr ** 2)}


def one_split(table, weight, rng, reps, sizes, rho):
    calib = np.zeros(len(weight), bool)
    for g in ("inscope", *core.TIERS):
        idx = rng.permutation(np.flatnonzero((table["group"] == g) & (weight > 0)))
        calib[idx[: len(idx) // 2]] = True
    p = cells(table, weight * ~calib, rho)
    planned = planned_rates(table, weight * calib)
    truth = (p * E_CELL).sum(1)
    out = {}
    for i, sc in enumerate(SCENARIOS):
        for design, rate in (("uniform", np.ones(3)), ("stratified", planned), ("oracle", oracle_rates(p[i]))):
            r = rate[STRATUM]
            q = p[i] * r / (p[i] * r).sum()
            for n in sizes:
                human, rest = rng.multinomial(n // 4, q, reps), rng.multinomial(n - n // 4, q, reps)
                for name, (v, lo, hi) in estimates(human, rest, 1 / r).items():
                    d = v - truth[i]
                    out[name, design, n, sc] = np.array([d.mean(), (d ** 2).mean(), ((lo <= truth[i]) & (truth[i] <= hi)).mean()])
    return out


def summary(tables, weight, seeds, splits, rng, reps, sizes, rho):
    acc = {}
    for s in seeds:
        for _ in range(splits):
            for k, v in one_split(tables[s], weight, rng, reps, sizes, rho).items():
                acc.setdefault(k, []).append(v)
    out = {}
    for k, v in acc.items():
        bias, mse, cover = np.mean(v, 0)
        out[(*k, "bias")], out[(*k, "rmse")], out[(*k, "coverage")] = 100 * bias, 100 * np.sqrt(mse), 100 * cover
    for name, design, n, sc in list(acc):
        if design != "uniform":
            out[name, design, n, sc, "rmse_reduction"] = 100 * (1 - out[name, design, n, sc, "rmse"] / out[name, "uniform", n, sc, "rmse"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--auditor", default="qwen3_14b")
    ap.add_argument("--auditor-file")
    ap.add_argument("--corrected-labels")
    ap.add_argument("--sizes", type=int, nargs="+", default=[400])
    ap.add_argument("--rho", type=float, default=0.3)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--rng", type=int, default=20261225)
    args = ap.parse_args()
    np.seterr(all="ignore")
    warnings.simplefilter("ignore", RuntimeWarning)
    repo = core.Repo(args.repo, corrections=args.corrected_labels)
    auditor = core.load_labels(args.auditor_file or Path(args.repo) / "results" / "e2e" / f"raw_labse_{args.auditor}.jsonl")
    tables = {s: core.build_table(repo, s, "fixed_0.8", "conformal_0.05", auditor, auditor) for s in core.SEEDS}
    group, rng = tables[core.SEEDS[0]]["group"], np.random.default_rng(args.rng)
    point = summary(tables, np.ones(len(group)), core.SEEDS, 200, rng, 500, args.sizes, args.rho)
    draws = []
    for _ in range(args.draws):
        weight = np.zeros(len(group))
        for g in ("inscope", *core.TIERS):
            idx = np.flatnonzero(group == g)
            weight += np.bincount(rng.choice(idx, len(idx)), minlength=len(group))
        draws.append(summary(tables, weight, rng.choice(core.SEEDS, len(core.SEEDS)), 5, rng, 300, args.sizes, args.rho))
    d = pd.DataFrame(draws)
    lo, hi = d.quantile(0.025), d.quantile(0.975)
    pd.DataFrame([(*k, v, lo[k], hi[k]) for k, v in point.items()],
                 columns=["estimator", "design", "audits", "scenario", "measure", "value", "low", "high"]).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
