from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import core

TRAFFIC = {"none": {}, "reddit": {"reddit": 1}, "adv": {"adv": 1}, "combined": {t: 1 / 3 for t in core.TIERS}}
MEASURES = ["error_before", "error_after", "change", "newly_escalated", "second_stage_error_on_new",
            "classifier_error_on_new", "correct_oos_overturned"]


def statistics(tables, models, weight, seeds, rho):
    out = {}
    for traffic, mix in TRAFFIC.items():
        shares = {"inscope": 1 - rho * bool(mix), **{t: rho * v for t, v in mix.items()}}
        for m in models:
            total = np.zeros(6)
            for s in seeds:
                t = tables[s, m]
                p = np.zeros(len(weight))
                for g, share in shares.items():
                    i = t["group"] == g
                    p[i] = share * weight[i] / weight[i].sum()
                new = t["accept"] & ~t["accept_strict"]
                bad = ~t["final_ok_strict"]
                total += [(p * ~t["final_ok"]).sum(), (p * bad).sum(), (p * new).sum(), (p * new * bad).sum(),
                          (p * new * t["E"]).sum(), (p * new * bad * ~t["E"] * t["pred_oos"]).sum()]
            b, a, n, second, first, overturned = total / len(seeds) * 100
            out[traffic, m] = np.array([b, a, a - b, n, 100 * second / n, 100 * first / n, overturned])
        out[traffic, "difference"] = out[traffic, models[0]] - out[traffic, models[1]]
    return pd.DataFrame(out, index=MEASURES).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra-file")
    ap.add_argument("--corrected-labels")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--rho", type=float, default=0.3)
    ap.add_argument("--rng", type=int, default=20261223)
    args = ap.parse_args()
    raw = Path(args.repo) / "results" / "e2e"
    source = {"qwen2.5:32b": raw / "raw_labse_qwen2_5_32b.jsonl", "qwen3:14b": raw / "raw_labse_qwen3_14b.jsonl"}
    if args.extra_file:
        source["extra"] = args.extra_file
    labels = {m: core.load_labels(p) for m, p in source.items()}
    models, rows = list(labels), []
    for name, path in (("original", None), ("corrected", args.corrected_labels)):
        if name == "corrected" and not path:
            continue
        rng = np.random.default_rng(args.rng)
        repo = core.Repo(args.repo, corrections=path)
        tables = {(s, m): core.build_table(repo, s, "fixed_0.8", "conformal_0.05", v, v) for s in core.SEEDS for m, v in labels.items()}
        group = tables[core.SEEDS[0], models[0]]["group"]
        point = statistics(tables, models, np.ones(len(group)), core.SEEDS, args.rho)
        draws = []
        for _ in range(args.draws):
            weight = np.zeros(len(group))
            for g in ("inscope", *core.TIERS):
                i = np.flatnonzero(group == g)
                weight += np.bincount(rng.choice(i, len(i)), minlength=len(group))
            draws.append(statistics(tables, models, weight, rng.choice(core.SEEDS, len(core.SEEDS)), args.rho).to_numpy())
        low, high = np.nanpercentile(draws, [2.5, 97.5], axis=0)
        rows += [[name, *point.index[i], MEASURES[j], point.iat[i, j], low[i, j], high[i, j]]
                 for i in range(len(point)) for j in range(len(MEASURES))]
    pd.DataFrame(rows, columns=["labels", "traffic", "second_stage", "measure", "value", "low", "high"]).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
