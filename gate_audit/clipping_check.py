from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

HUMAN, KNOWN = 100, 400
NOISE = {"5%": (0.05, 0.05), "10%": (0.10, 0.10), "20%": (0.20, 0.20), "observed": (0.028, 0.171)}


def unclipped_estimates(risk, e0, e1, rng, reps):
    half = KNOWN // 2
    marked = rng.binomial(HUMAN, (1 - risk) * e0 + risk * (1 - e1), reps) / HUMAN
    p0 = (rng.binomial(half, e0, reps) + 0.5) / (half + 1)
    p1 = (rng.binomial(half, e1, reps) + 0.5) / (half + 1)
    return (marked - p0) / np.maximum(1 - p0 - p1, 0.1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--error-rates", type=float, nargs="+", default=[0.007, 0.132])
    ap.add_argument("--reps", type=int, default=2000000)
    ap.add_argument("--rng", type=int, default=20261225)
    args = ap.parse_args()
    rng, rows = np.random.default_rng(args.rng), []
    for risk in args.error_rates:
        for noise, (e0, e1) in NOISE.items():
            raw = unclipped_estimates(risk, e0, e1, rng, args.reps)
            for name, est in (("unclipped", raw), ("clipped", np.clip(raw, 0, 1))):
                gap = 100 * (est - risk)
                rows.append({"true_error": risk, "noise": noise, "estimate": name, "bias": gap.mean(),
                             "rmse": np.sqrt((gap ** 2).mean()), "share_below_zero": 100 * (raw < 0).mean()})
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
