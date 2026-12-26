from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import core
import monitors as mon

REAL = ["gen", "reddit", "adv", "combined"]
STRESS = ["silent", "benign_lowconf", "benign_oos"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--auditor", default="qwen3_14b")
    ap.add_argument("--stage2", default="qwen2_5_32b")
    ap.add_argument("--auditor-file")
    ap.add_argument("--corrected-labels")
    ap.add_argument("--gate", default="fixed_0.8", choices=core.GATES)
    ap.add_argument("--strict", default="conformal_0.05", choices=core.GATES)
    ap.add_argument("--rates", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.05])
    ap.add_argument("--rho", type=float, default=0.3)
    ap.add_argument("--n-pre", type=int, default=5000)
    ap.add_argument("--n-post", type=int, default=15000)
    ap.add_argument("--false-alarm", type=float, default=0.05)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--human-share", type=float, default=0.25)
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--calib-reps", type=int, default=300)
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--rng", type=int, default=20261222)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.splits, args.calib_reps, args.reps = 2, 100, 10
    return args


def exp1_gates(tables):
    rows = []
    for gate, per_seed in tables.items():
        for seed, t in per_seed.items():
            ins, a = t["group"] == "inscope", t["accept"]
            row = {"gate": gate, "seed": seed, "inscope_accepted": a[ins].mean(),
                   "inscope_accepted_error": t["E"][ins & a].mean(),
                   "inscope_cascade_error": 1 - t["final_ok"][ins].mean(),
                   "inscope_false_rejection": t["final_oos"][ins].mean()}
            for g in core.TIERS:
                m = t["group"] == g
                row.update({f"{g}_accepted": a[m].mean(), f"{g}_wrong_and_accepted": (a & t["E"])[m].mean(),
                            f"{g}_recall": t["final_oos"][m & (t["gold"] == core.OOS)].mean()})
            rows.append(row)
    return pd.DataFrame(rows)


def auditor_table(tables):
    rows = []
    for gate, per_seed in tables.items():
        for g in ["inscope", *core.TIERS]:
            c = np.sum([mon.judge_counts(t, (t["group"] == g) & t["accept"]) for t in per_seed.values()], 0)
            rows.append({"gate": gate, "group": g, "errors": c[1], "caught": c[0], "sensitivity": c[0] / max(c[1], 1),
                         "correct": c[3], "specificity": c[2] / max(c[3], 1)})
    return pd.DataFrame(rows)


def make_monitors(calib, args):
    out = {("confidence", 0.0): mon.FreeMonitor(calib, "conf", -1), ("oos_rate", 0.0): mon.FreeMonitor(calib, "pred_oos", 1)}
    for r in args.rates:
        kw = {"delta": args.delta}
        out[("audit_uniform", r)] = mon.AuditMonitor(calib, r, **kw)
        out[("audit_stratified", r)] = mon.AuditMonitor(calib, r, design="stratified", **kw)
        out[("audit_window", r)] = mon.AuditMonitor(calib, r, rule="window", **kw)
        out[("audit_perfect", r)] = mon.AuditMonitor(calib, r, signal="E", **kw)
    return out


def exp2_detection(calib, stream, args, rng, tag):
    rows, base, n = [], core.mixture(stream, "none", 0), args.n_pre + args.n_post
    for (name, rate), m in make_monitors(calib, args).items():
        h = mon.calibrate(m, calib, n, args.calib_reps, args.false_alarm, rng)
        for sc in ["none", *REAL, *STRESS]:
            post = core.mixture(stream, sc, args.rho)
            if post is None:
                continue
            t, stat, cost = m.run(stream, base, post, args.n_pre, args.n_post, args.reps, rng)
            alarm = mon.first_alarm(t, stat, h)
            for a, c in zip(alarm, cost):
                rows.append({**tag, "monitor": name, "rate": rate, "scenario": sc, "alarm": a, "audit_share": c,
                             "risk_before": core.accepted_risk(stream, base), "risk_after": core.accepted_risk(stream, post)})
    return rows


def exp3_estimation(calib, stream, args, rng, tag, sizes=(100, 200, 400, 1000)):
    rows, acc = [], calib["accept"]
    known = mon.judge_counts(calib, acc & (calib["group"] == "inscope"))
    mixed = mon.judge_counts(calib, acc)
    for sc in ["none", *REAL]:
        p = core.mixture(stream, sc, args.rho) * stream["accept"]
        truth = core.accepted_risk(stream, p)
        for n in sizes:
            idx = mon.draw(p, (args.reps, n), rng)
            E, J = stream["E"][idx], stream["J"][idx]
            x, h = J.sum(1), max(int(n * args.human_share), 10)
            human = E[:, :h].sum(1)
            res = {"raw_judge": (x / n, *mon.jeffreys(x, n)),
                   "sesp_inscope_calib": mon.rogan_gladen(x, n, known, rng),
                   "sesp_mixed_calib": mon.rogan_gladen(x, n, mixed, rng),
                   "human_only": (human / h, *mon.jeffreys(human, h)),
                   "judge_plus_human": mon.ppi(E, J, h)}
            for name, (est, lo, hi) in res.items():
                ok = ~np.isnan(est)
                rows.append({**tag, "scenario": sc, "n": n, "estimator": name, "truth": truth, "undefined": 1 - ok.mean(),
                             "bias": (est[ok] - truth).mean() if ok.any() else np.nan,
                             "mse": ((est[ok] - truth) ** 2).mean() if ok.any() else np.nan,
                             "coverage": ((lo <= truth) & (truth <= hi)).mean(), "width": (hi - lo).mean(),
                             "human_labels": h if "human" in name else 0})
    return rows


def exp4_sampling(calib, stream, args, tag):
    rows = []
    for rate in args.rates:
        for sc in ["none", *REAL]:
            p, a, J = core.mixture(stream, sc, args.rho), stream["accept"], stream["J"]
            q, res = (p * a * J).sum(), {}
            for d in ("uniform", "stratified"):
                pi = mon.AuditMonitor(calib, rate, design=d).pi[stream["stratum"]]
                res[d] = ((p * a * J / pi).sum() - q ** 2, (p * a * pi).sum())
            (vu, cu), (vs, cs) = res["uniform"], res["stratified"]
            rows.append({**tag, "rate": rate, "scenario": sc, "variance_ratio_same_cost": vs * cs / (vu * cu) if vu > 0 else np.nan, "cost_ratio": cs / cu})
    return rows


def exp5_adaptation(stream, detection, args, tag):
    rows, alarms = [], pd.DataFrame(detection)
    for sc in ["none", *REAL]:
        p = core.mixture(stream, sc, args.rho)
        base = core.mixture(stream, "none", 0)
        err = lambda w, c: float((w * ~stream[c]).sum())
        llm = lambda w, c: float((w * ~stream[c]).sum())
        n1, n2 = args.n_pre, args.n_post
        policies = {("never", 0.0): np.array([np.inf]), ("always", 0.0): np.array([0.0])}
        sel = alarms[alarms.scenario == sc]
        for key, g in sel.groupby(["monitor", "rate"]):
            policies[key] = g.alarm.to_numpy()
        for (name, rate), t in policies.items():
            before = np.minimum(t, n1)
            after = np.clip(t - n1, 0, n2)
            share = sel[(sel.monitor == name) & (sel.rate == rate)].audit_share.mean() if name not in ("never", "always") else 0.0
            calls = (before * llm(base, "accept") + (n1 - before) * llm(base, "accept_strict")
                     + after * llm(p, "accept") + (n2 - after) * llm(p, "accept_strict")) / (n1 + n2)
            rows.append({**tag, "scenario": sc, "policy": name, "rate": rate,
                         "cascade_error_after_shift": ((after * err(p, "final_ok") + (n2 - after) * err(p, "final_ok_strict")) / n2).mean(),
                         "llm_calls": calls.mean() + share})
    return rows


def summarise_detection(df, args):
    rows = []
    for key, g in df.groupby(["monitor", "rate", "scenario"]):
        after = g[g.alarm > args.n_pre]
        delay = after.alarm - args.n_pre
        med = float(np.median(delay)) if len(delay) else np.inf
        rows.append({**dict(zip(["monitor", "rate", "scenario"], key)),
            "false_alarm_before_shift": (g.alarm <= args.n_pre).mean(), "alarm_after_shift": np.isfinite(after.alarm).mean(),
            "alarm_anywhere": np.isfinite(g.alarm).mean(),
            "median_delay": med, "audit_share": g.audit_share.mean(),
            "risk_before": g.risk_before.mean(), "risk_after": g.risk_after.mean()})
    return pd.DataFrame(rows)


def summarise(df, keys, values):
    per_seed = df.groupby([*keys, "seed"])[values].mean()
    g = per_seed.groupby(level=keys)
    return g.mean().join(g.std(ddof=1), rsuffix="_seed_sd").reset_index()


def main():
    args, start = parse_args(), time.time()
    repo, out = core.Repo(args.repo, corrections=args.corrected_labels), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = Path(args.repo) / "results" / "e2e"
    auditor_path = Path(args.auditor_file) if args.auditor_file else raw / f"raw_labse_{args.auditor}.jsonl"
    stage2_path = raw / f"raw_labse_{args.stage2}.jsonl"
    if auditor_path.resolve() == stage2_path.resolve():
        raise SystemExit("Auditor and stage 2 must be different models.")
    auditor, stage2 = core.load_labels(auditor_path), core.load_labels(stage2_path)
    tables = {g: {s: core.build_table(repo, s, g, args.strict, auditor, stage2) for s in core.SEEDS} for g in core.GATES}
    e1 = exp1_gates(tables)
    e1.to_csv(out / "exp1_gates_per_seed.csv", index=False)
    e1.drop(columns="seed").groupby("gate").agg(["mean", "std"]).to_csv(out / "exp1_gates.csv")
    auditor_table(tables).to_csv(out / "auditor_quality.csv", index=False)

    rng = np.random.default_rng(args.rng)
    det, est, smp, ada = [], [], [], []
    for seed in core.SEEDS:
        for split in range(args.splits):
            tag = {"seed": seed, "split": split}
            calib, stream = core.split_half(tables[args.gate][seed], rng)
            d = exp2_detection(calib, stream, args, rng, tag)
            det += d
            est += exp3_estimation(calib, stream, args, rng, tag)
            smp += exp4_sampling(calib, stream, args, tag)
            ada += exp5_adaptation(stream, d, args, tag)
        print(f"model seed {seed} done, {time.time() - start:.0f}s", flush=True)

    det = pd.DataFrame(det)
    det.to_csv(out / "exp2_runs.csv.gz", index=False)
    summarise_detection(det, args).to_csv(out / "exp2_detection.csv", index=False)
    e3 = summarise(pd.DataFrame(est), ["scenario", "n", "estimator"],
                   ["truth", "bias", "mse", "coverage", "width", "undefined", "human_labels"])
    e3["rmse"] = np.sqrt(e3["mse"])
    e3.to_csv(out / "exp3_estimation.csv", index=False)
    summarise(pd.DataFrame(smp), ["rate", "scenario"], ["variance_ratio_same_cost", "cost_ratio"]).to_csv(out / "exp4_sampling.csv", index=False)
    summarise(pd.DataFrame(ada), ["scenario", "policy", "rate"], ["cascade_error_after_shift", "llm_calls"]).to_csv(out / "exp5_adaptation.csv", index=False)
    config = {**vars(args), "excluded_texts": sorted(repo.conflicts), "auditor_source": auditor_path.name, "stage2_source": stage2_path.name}
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved to {out.resolve()}")


if __name__ == "__main__":
    main()
