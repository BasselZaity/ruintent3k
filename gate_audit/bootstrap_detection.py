from __future__ import annotations

import argparse
import ctypes
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import core

HERE = Path(__file__).resolve().parent
AUDITORS = ["deepseek", "qwen2.5", "qwen3"]
GROUPS = ["inscope", "gen", "reddit", "adv"]
SCENARIOS = ["none", "reddit", "adv", "combined"]
METHODS = ["deployable", "retrospective"]
RATES = [0.01, 0.05]
MONITORS = [("confidence", 0.0, "")] + [("audit_uniform", r, a) for a in AUDITORS for r in RATES]
N_PRE, N_POST = 5000, 15000


def library():
    out, src = HERE / "detection_kernel.so", HERE / "detection_kernel.c"
    if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(src), "-o", str(out), "-lm"], check=True)
    return ctypes.CDLL(str(out))


def load(repo_path):
    repo, raw = core.Repo(repo_path), Path(repo_path) / "results" / "e2e"
    sources = [HERE / "auditor_deepseek.jsonl", raw / "raw_labse_qwen2_5_32b.jsonl", raw / "raw_labse_qwen3_14b.jsonl"]
    labels = [core.load_labels(p) for p in sources]
    tables = {}
    for s in core.SEEDS:
        t = [core.build_table(repo, s, "fixed_0.8", "conformal_0.05", a, a) for a in labels]
        tables[s] = (t[0]["group"], t[0]["conf"].astype(np.float64), t[0]["accept"].astype(np.uint8),
                     np.stack([x["J"] for x in t]).astype(np.uint8))
    return tables


def evaluate(job):
    tables, draw, resample, splits, reps, key = job
    lib, rng = library(), np.random.default_rng([key, draw])
    group = tables[core.SEEDS[0]][0]
    members = [np.flatnonzero(group == g) for g in GROUPS]
    seeds = list(core.SEEDS)
    if resample:
        members = [rng.choice(m, len(m)) for m in members]
        seeds = [seeds[i] for i in rng.integers(0, len(seeds), len(seeds))]
    ptr = lambda a, t: a.ctypes.data_as(ctypes.POINTER(t))
    sizes, rates = np.array([len(m) for m in members], np.int32), np.array(RATES)
    alarms = []
    for s in seeds:
        _, conf, accept, flags = tables[s]
        for _ in range(splits):
            index = np.concatenate(members).astype(np.int32)
            out = np.empty((len(MONITORS), 2, len(SCENARIOS), reps))
            lib.run_case(len(conf), ptr(conf, ctypes.c_double), ptr(accept, ctypes.c_uint8), ptr(flags, ctypes.c_uint8),
                         ptr(index, ctypes.c_int), ptr(sizes, ctypes.c_int), ptr(rates, ctypes.c_double), N_PRE, N_POST,
                         50, 40, 400, reps, ctypes.c_uint64(int(rng.integers(1, 2 ** 62))), ptr(out, ctypes.c_double))
            alarms.append(out)
    a = np.concatenate(alarms, axis=-1)
    share = 100 * np.isfinite(a).mean(-1)
    delay = np.empty_like(share)
    for i in np.ndindex(share.shape):
        late = np.sort(a[i][a[i] > N_PRE] - N_PRE)
        delay[i] = np.quantile(late, 0.5, method="higher")
    return share, delay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--rng", type=int, default=20261226)
    ap.add_argument("--keep")
    args = ap.parse_args()
    library()
    tables = load(args.repo)
    point = evaluate((tables, 0, False, 40, args.reps, args.rng))
    jobs = ((tables, d, True, args.splits, args.reps, args.rng) for d in range(1, args.draws + 1))
    with ProcessPoolExecutor(args.workers) as pool:
        draws = list(pool.map(evaluate, jobs))
    if args.keep:
        np.savez_compressed(args.keep, share=[d[0] for d in draws], delay=[d[1] for d in draws])
    rows = []
    for name, k in (("alarm_share", 0), ("median_delay", 1)):
        b = np.stack([d[k] for d in draws])
        low, mid, high = (np.quantile(b, q, axis=0, method="higher") for q in (0.025, 0.5, 0.975))
        for m, (monitor, rate, auditor) in enumerate(MONITORS):
            for l, method in enumerate(METHODS):
                for s, sc in enumerate(SCENARIOS):
                    i = (m, l, s)
                    rows.append((monitor, rate, auditor, method, sc, name, point[k][i], low[i], mid[i], high[i]))
    pd.DataFrame(rows, columns=["monitor", "rate", "auditor", "method", "scenario", "measure", "value", "low",
                                "bootstrap_median", "high"]).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
