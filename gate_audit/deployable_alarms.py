from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import core
import monitors as mon

SCENARIOS = ["none", "reddit", "adv", "combined", "silent"]


def make_monitors(calib, rates, free):
    out = {}
    if free:
        out["confidence", 0.0] = mon.FreeMonitor(calib, "conf", -1)
        out["oos_rate", 0.0] = mon.FreeMonitor(calib, "pred_oos", 1)
    for r in rates:
        out["audit_uniform", r] = mon.AuditMonitor(calib, r)
        out["audit_perfect", r] = mon.AuditMonitor(calib, r, signal="E")
    return out


def in_sample_thresholds(calib, args, rng):
    n = args.n_pre + args.n_post
    monitors = make_monitors(calib, args.rates, args.free)
    return {k: max(mon.calibrate(m, calib, n, 300, args.level, rng), 1e-9) for k, m in monitors.items()}


def nested_thresholds(calib, args, rng):
    n, peaks = args.n_pre + args.n_post, {}
    for _ in range(args.folds):
        fit, held = core.split_half(calib, rng)
        base = core.mixture(held, "none", 0)
        for key, m in make_monitors(fit, args.rates, args.free).items():
            peaks.setdefault(key, []).append(m.run(held, base, base, n, 0, args.fold_reps, rng)[1].max(1))
    return {k: max(float(np.quantile(np.concatenate(p), 1 - args.level)), 1e-9) for k, p in peaks.items()}


def summarise(runs, n_pre):
    out = []
    for key, g in runs.groupby(["monitor", "rate", "method", "scenario"]):
        late = g[g.alarm > n_pre]
        delay = np.sort(late.alarm.to_numpy() - n_pre)
        per_split = np.isfinite(g.alarm).groupby([g.seed, g.split]).mean()
        out.append((*key, 100 * np.isfinite(g.alarm).mean(), 100 * (g.alarm <= n_pre).mean(),
                    100 * np.isfinite(late.alarm).mean(), float(np.quantile(delay, 0.5, method="higher")),
                    float(np.quantile(delay, 0.9, method="higher")), 100 * (per_split > 0.05).mean(),
                    float(g.threshold.median())))
    return pd.DataFrame(out, columns=["monitor", "rate", "method", "scenario", "alarm_anywhere", "alarm_before_shift",
                                      "detected", "median_delay", "delay_90", "splits_above_5", "median_threshold"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--auditor", default="qwen3_14b")
    ap.add_argument("--auditor-file")
    ap.add_argument("--corrected-labels")
    ap.add_argument("--rates", type=float, nargs="+", default=[0.01, 0.05])
    ap.add_argument("--no-free", dest="free", action="store_false")
    ap.add_argument("--level", type=float, default=0.05)
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--folds", type=int, default=50)
    ap.add_argument("--fold-reps", type=int, default=40)
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--n-pre", type=int, default=5000)
    ap.add_argument("--n-post", type=int, default=15000)
    ap.add_argument("--rho", type=float, default=0.3)
    ap.add_argument("--rng", type=int, default=20261225)
    ap.add_argument("--keep")
    args = ap.parse_args()
    repo, rng = core.Repo(args.repo, corrections=args.corrected_labels), np.random.default_rng(args.rng)
    raw = Path(args.repo) / "results" / "e2e"
    auditor = core.load_labels(args.auditor_file or raw / f"raw_labse_{args.auditor}.jsonl")

    rows = []
    for seed in core.SEEDS:
        table = core.build_table(repo, seed, "fixed_0.8", "conformal_0.05", auditor, auditor)
        for split in range(args.splits):
            calib, stream = core.split_half(table, rng)
            thresholds = {"in_sample": in_sample_thresholds(calib, args, rng), "nested": nested_thresholds(calib, args, rng)}
            base = core.mixture(stream, "none", 0)
            for key, m in make_monitors(calib, args.rates, args.free).items():
                for sc in SCENARIOS:
                    post = core.mixture(stream, sc, args.rho)
                    if post is None:
                        continue
                    t, stat, _ = m.run(stream, base, post, args.n_pre, args.n_post, args.reps, rng)
                    for method, h in thresholds.items():
                        rows += [(*key, method, sc, seed, split, h[key], x) for x in mon.first_alarm(t, stat, h[key])]
        print(f"model seed {seed} done", flush=True)
    runs = pd.DataFrame(rows, columns=["monitor", "rate", "method", "scenario", "seed", "split", "threshold", "alarm"])
    if args.keep:
        runs.to_csv(args.keep, index=False)
    summarise(runs, args.n_pre).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
