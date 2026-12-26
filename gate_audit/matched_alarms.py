from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import core
import monitors as mon

SCENARIOS = ["none", "reddit", "adv", "combined"]


def make_monitors(calib, rates):
    out = {("confidence", 0.0): mon.FreeMonitor(calib, "conf", -1), ("oos_rate", 0.0): mon.FreeMonitor(calib, "pred_oos", 1)}
    for r in rates:
        out["audit_uniform", r] = mon.AuditMonitor(calib, r)
        out["audit_stratified", r] = mon.AuditMonitor(calib, r, design="stratified")
        out["audit_perfect", r] = mon.AuditMonitor(calib, r, signal="E")
    return out


def pooled_factor(peaks, limits, alpha):
    ratio = np.concatenate([p / h for p, h in zip(peaks, limits)])
    return float(np.quantile(ratio, 1 - alpha))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--auditor", default="qwen3_14b")
    ap.add_argument("--auditor-file")
    ap.add_argument("--corrected-labels")
    ap.add_argument("--rates", type=float, nargs="+", default=[0.01, 0.05])
    ap.add_argument("--levels", type=float, nargs="+", default=[0.05, 0.10])
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--threshold-reps", type=int, default=400)
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--n-pre", type=int, default=5000)
    ap.add_argument("--n-post", type=int, default=15000)
    ap.add_argument("--rho", type=float, default=0.3)
    ap.add_argument("--rng", type=int, default=20261223)
    ap.add_argument("--keep")
    args = ap.parse_args()
    repo, rng = core.Repo(args.repo, corrections=args.corrected_labels), np.random.default_rng(args.rng)
    raw, n = Path(args.repo) / "results" / "e2e", args.n_pre + args.n_post
    auditor = core.load_labels(args.auditor_file or raw / f"raw_labse_{args.auditor}.jsonl")
    tables = {s: core.build_table(repo, s, "fixed_0.8", "conformal_0.05", auditor, auditor) for s in core.SEEDS}

    cases, limits, peaks = [], {}, {}
    for seed in core.SEEDS:
        for split in range(args.splits):
            calib, stream = core.split_half(tables[seed], rng)
            base, monitors = core.mixture(stream, "none", 0), make_monitors(calib, args.rates)
            cases.append((seed, split, stream, base, monitors))
            for key, m in monitors.items():
                limits.setdefault(key, []).append(max(mon.calibrate(m, calib, n, 300, 0.05, rng), 1e-9))
                peaks.setdefault(key, []).append(np.concatenate(
                    [m.run(stream, base, base, n, 0, r, rng)[1].max(1) for r in mon.chunks(args.threshold_reps)]))

    rows = []
    for key in limits:
        factor = {a: pooled_factor(peaks[key], limits[key], a) for a in args.levels}
        for i, (seed, split, stream, base, monitors) in enumerate(cases):
            thresholds = {("calibrated", 0.05): limits[key][i]}
            for a in args.levels:
                thresholds["matched_per_split", a] = float(np.quantile(peaks[key][i], 1 - a))
                thresholds["matched_pooled", a] = factor[a] * limits[key][i]
            for sc in SCENARIOS:
                post = core.mixture(stream, sc, args.rho)
                t, stat, _ = monitors[key].run(stream, base, post, args.n_pre, args.n_post, args.reps, rng)
                for (method, a), h in thresholds.items():
                    rows += [(*key, method, a, sc, seed, split, h, x) for x in mon.first_alarm(t, stat, h)]
    runs = pd.DataFrame(rows, columns=["monitor", "rate", "method", "level", "scenario", "seed", "split", "threshold", "alarm"])
    if args.keep:
        runs.to_csv(args.keep, index=False)
    out = []
    for k, g in runs.groupby(["monitor", "rate", "method", "level", "scenario"]):
        late = g[g.alarm > args.n_pre]
        delay = np.sort(late.alarm.to_numpy() - args.n_pre)
        out.append((*k, 100 * np.isfinite(g.alarm).mean(), 100 * np.isfinite(late.alarm).mean(), float(np.quantile(delay, 0.5, method="higher")),
                    float(np.quantile(delay, 0.9, method="higher")), float(g.threshold.median())))
    pd.DataFrame(out, columns=["monitor", "rate", "method", "level", "scenario", "alarm_anywhere", "detected",
                               "median_delay", "delay_90", "median_threshold"]).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
