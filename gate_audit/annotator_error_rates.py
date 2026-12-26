from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import core

ANNOTATORS = ["A1", "A2", "A3", "A4"]


def judgments(repo, votes):
    rows = []
    for seed in core.SEEDS:
        it = repo.items(seed)
        accepted = core.softmax(it["z"], repo.temperature(seed)).max(1) >= 0.8
        known = {core.norm(t): (core.CLASSES[p], a) for t, p, a in zip(it["text"], it["z"].argmax(1), accepted)}
        for r in votes.itertuples():
            prediction, ok = known[core.norm(r.text)]
            for a in ANNOTATORS if ok else []:
                others = pd.Series([getattr(r, b) for b in ANNOTATORS if b != a]).value_counts()
                if others.iloc[0] >= 2:
                    wrong, says = others.index[0] != prediction, getattr(r, a) != prediction
                    rows.append((r.id, r.kind, wrong, says != wrong))
    return pd.DataFrame(rows, columns=["id", "kind", "wrong", "flip"])


def counts(d):
    return np.array([d.flip.sum(), len(d), (d.flip & ~d.wrong).sum(), (~d.wrong).sum(), (d.flip & d.wrong).sum(), d.wrong.sum()])


def rates(c):
    return 100 * np.array([c[0] / c[1], c[2] / max(c[3], 1), c[4] / max(c[5], 1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--votes", default="relabel/annotation_votes.csv")
    ap.add_argument("--error-rates", type=float, nargs="+", default=[0.007, 0.042, 0.057, 0.132])
    ap.add_argument("--draws", type=int, default=20000)
    args = ap.parse_args()
    data, rng = judgments(core.Repo(args.repo), pd.read_csv(args.votes)), np.random.default_rng(3)
    for name, d in (("all 80 requests", data), ("random controls", data[data.kind == "control"])):
        per = np.array([counts(g) for _, g in d.groupby("id")])
        draws = [rates(per[rng.integers(0, len(per), len(per))].sum(0)) for _ in range(args.draws)]
        low, high = np.percentile(draws, [2.5, 97.5], axis=0)
        print(f"{name} ({len(per)} accepted by the gate)")
        for label, v, a, b in zip(("any error", "false error", "missed error"), rates(per.sum(0)), low, high):
            print(f"  {label}: {v:.1f}% [{a:.1f}, {b:.1f}]")
        p0, p1 = rates(per.sum(0))[1:] / 100
        f0, f1 = np.array(draws)[:, 1:].T / 100
        for r in args.error_rates:
            low, high = np.percentile(100 * (f0 * (1 - r) - f1 * r), [2.5, 97.5])
            print(f"  bias at a true error rate of {100 * r:.1f}%: {100 * (p0 * (1 - r) - p1 * r):.1f} [{low:.1f}, {high:.1f}] points")
        low, high = np.percentile(1 - f0 - f1, [2.5, 97.5])
        print(f"  scale of a change: {1 - p0 - p1:.2f} [{low:.2f}, {high:.2f}]")
        low, high = np.percentile(100 * f0 / np.maximum(f0 + f1, 1e-9), [2.5, 97.5])
        print(f"  bias is zero at a true error rate of {100 * p0 / (p0 + p1):.0f}% [{low:.0f}, {high:.0f}]")


if __name__ == "__main__":
    main()
