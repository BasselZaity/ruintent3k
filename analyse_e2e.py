from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from run_e2e_all_seeds import CLASSES, GROUPS, OUT, ROOT, SEEDS, build_gates, load_items, load_prompts, parse, post

MAIN_GATES = ["classifier_only", "llm_only", "fixed_0.9", "fixed_0.99_raw+oos", "calibrated_0.05",
              "calibrated_0.10", "calibrated_0.15", "calibrated_0.20", "energy_0.05", "energy_0.10"]
DETAIL_GATES = ["calibrated_0.05", "calibrated_0.10"]
METRICS = ["inscope_accuracy", "inscope_accuracy_filtered", "inscope_false_rejection", "inscope_misrouted",
           "inscope_invalid", "inscope_escalated", "all_escalated", "gen_rejection", "reddit_rejection",
           "adv_rejection", "oos_invalid", "adv_misses_escalated", "adv_misses_recovered",
           "reddit_misses_escalated", "reddit_misses_recovered", "oos_rejection_undone",
           "inscope_fixed", "inscope_broken"]


def pct(mask):
    return round(float(np.mean(mask)) * 100, 2) if len(mask) else None


def stats(values):
    v = [x for x in values if x is not None]
    if not v:
        return None
    return {"mean": round(float(np.mean(v)), 2), "sd": round(float(np.std(v)), 2),
            "min": round(float(min(v)), 2), "max": round(float(max(v)), 2)}


def read_raw(path):
    answers = {}
    bad = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue
        answers[(r["seed"], r["idx"])] = r
    return answers, bad


def load_seed(store, key, seed, answers, aliases):
    items = load_items(store, key, seed)
    rows = [answers[(seed, i)] for i in range(len(items))]
    for it, r in zip(items, rows):
        if it["text"] != r["text"] or it["gold"] != r["gold"]:
            raise SystemExit(f"seed {seed}, item {r['idx']}: answer log does not match the data")
    z = np.stack([i["z"] for i in items])
    return {"z": z, "text": [i["text"] for i in items], "group": np.array([i["group"] for i in items]),
            "gold": np.array([i["gold"] for i in items]), "filtered": np.array([i["filtered"] for i in items]),
            "stage1": np.array(CLASSES)[z.argmax(1)], "llm": np.array([parse(r["raw"], aliases) for r in rows]),
            "raw": [r["raw"] for r in rows], "ms": np.array([r["ms"] for r in rows])}


def measure(d, esc):
    final = np.where(esc, d["llm"], d["stage1"])
    ok = final == d["gold"]
    s1ok = d["stage1"] == d["gold"]
    ins = d["group"] == "inscope"
    oos = ~ins
    row = {"inscope_accuracy": pct(ok[ins]), "inscope_accuracy_filtered": pct(ok[ins & d["filtered"]]),
           "inscope_false_rejection": pct(final[ins] == "OOS"),
           "inscope_misrouted": pct(~ok[ins] & (final[ins] != "OOS") & (final[ins] != "INVALID")),
           "inscope_invalid": pct(final[ins] == "INVALID"), "inscope_escalated": pct(esc[ins]),
           "all_escalated": pct(esc), "oos_invalid": pct(final[oos] == "INVALID"),
           "oos_rejection_undone": pct((s1ok & ~ok)[oos]),
           "inscope_fixed": pct((~s1ok & ok)[ins]), "inscope_broken": pct((s1ok & ~ok)[ins])}
    for g in GROUPS[1:]:
        m = d["group"] == g
        row[f"{g}_rejection"] = pct(ok[m])
        if g != "gen":
            miss = m & ~s1ok
            row[f"{g}_misses_escalated"] = pct(esc[miss])
            row[f"{g}_misses_recovered"] = pct(ok[miss])
    return row, final


def bootstrap(diffs, rng, n):
    x = np.mean(diffs, axis=0)
    if not len(x):
        return None
    b = x[rng.integers(0, len(x), (n, len(x)))].mean(1) * 100
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {"diff": round(float(x.mean()) * 100, 2), "ci95": [round(float(lo), 2), round(float(hi), 2)]}


def table(labels, predictions):
    cols = CLASSES + ["INVALID"]
    return {g: {c: int(((labels == g) & (predictions == c)).sum()) for c in cols if ((labels == g) & (predictions == c)).any()}
            for g in dict.fromkeys(labels.tolist())}


def mimics():
    data = json.loads((ROOT / "data" / "test" / "OOS_adversarial.json").read_text(encoding="utf-8"))
    return {r["text"]: r.get("mimics", "unknown") for r in data}


def examples(data, gate, kind, limit):
    count = Counter()
    info = {}
    for seed, d in data.items():
        esc = gate[seed]
        final = np.where(esc, d["llm"], d["stage1"])
        ok, s1ok, ins = final == d["gold"], d["stage1"] == d["gold"], d["group"] == "inscope"
        mask = {"valid_request_broken_by_llm": ins & s1ok & ~ok, "oos_rejection_undone_by_llm": ~ins & s1ok & ~ok,
                "oos_missed_by_cascade": ~ins & ~ok, "oos_recovered_by_llm": ~ins & ~s1ok & ok}[kind]
        for i in np.where(mask)[0]:
            k = (d["text"][i], d["group"][i], d["gold"][i])
            count[k] += 1
            info.setdefault(k, Counter())[final[i]] += 1
    return {"distinct": len(count), "top": [{"text": t, "group": g, "gold": y, "seeds": n, "answers": dict(info[(t, g, y)])}
                                            for (t, g, y), n in count.most_common(limit)]}


def analyse(path, key, store, aliases, args, rng):
    answers, bad = read_raw(path)
    per_seed = Counter(s for s, _ in answers)
    expected = {s: len(load_items(store, key, s)) for s in SEEDS}
    seeds = [s for s in SEEDS if all((s, i) in answers for i in range(expected[s]))]
    res = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "answers": len(answers),
           "unreadable_lines": bad, "answers_per_seed": {str(k): v for k, v in sorted(per_seed.items())},
           "complete_seeds": seeds}
    if not seeds:
        res["error"] = "no complete seed"
        return res, None
    data = {s: load_seed(store, key, s, answers, aliases) for s in seeds}
    gates = {s: {n: np.asarray(g(data[s]["z"]), bool) for n, g in build_gates(store, key, s).items()} for s in seeds}
    rows = {n: {s: measure(data[s], gates[s][n])[0] for s in seeds} for n in gates[seeds[0]]}
    res["gates"] = {n: {m: stats([r[m] for r in by.values()]) for m in METRICS} for n, by in rows.items()}
    res["per_seed"] = {n: {str(s): r for s, r in rows[n].items()} for n in MAIN_GATES if n in rows}
    res["cascade_minus_classifier"] = {}
    for n in MAIN_GATES:
        if n == "classifier_only" or n not in rows:
            continue
        out = {}
        for label, pick in (("inscope_accuracy", "inscope"), ("gen_rejection", "gen"), ("reddit_rejection", "reddit"),
                            ("adv_rejection", "adv")):
            diffs = []
            for s in seeds:
                d = data[s]
                m = d["group"] == pick
                final = np.where(gates[s][n], d["llm"], d["stage1"])
                diffs.append((final[m] == d["gold"][m]).astype(float) - (d["stage1"][m] == d["gold"][m]).astype(float))
            out[label] = bootstrap(np.stack(diffs), rng, args.bootstrap)
        res["cascade_minus_classifier"][n] = out
    gold = np.concatenate([np.where(d["group"] == "inscope", d["gold"], d["group"]) for d in data.values()])
    llm = np.concatenate([d["llm"] for d in data.values()])
    raw = [x for d in data.values() for x in d["raw"]]
    ms = np.concatenate([d["ms"] for d in data.values()])
    res["llm_alone_confusion"] = table(gold, llm)
    res["llm_invalid_percent"] = pct(llm == "INVALID")
    res["llm_invalid_examples"] = [{"raw": t[:160], "count": n} for t, n in
                                   Counter(x.strip() for x, y in zip(raw, llm) if y == "INVALID").most_common(15)]
    res["llm_distinct_raw_answers"] = len({x.strip() for x in raw})
    res["llm_ms"] = {"p50": round(float(np.percentile(ms, 50)), 1), "p95": round(float(np.percentile(ms, 95)), 1),
                     "mean": round(float(ms.mean()), 1), "max": round(float(ms.max()), 1)}
    mim = mimics()
    res["detail"] = {}
    for n in DETAIL_GATES:
        by_intent, by_mimic = {}, {}
        for c in CLASSES[:-1]:
            acc, rej, esc_, s1 = [], [], [], []
            a1, a2 = [], []
            for s in seeds:
                d, e = data[s], gates[s][n]
                final = np.where(e, d["llm"], d["stage1"])
                m = (d["group"] == "inscope") & (d["gold"] == c)
                acc.append(pct(final[m] == c))
                rej.append(pct(final[m] == "OOS"))
                esc_.append(pct(e[m]))
                s1.append(pct(d["stage1"][m] == c))
                q = (d["group"] == "adv") & np.array([mim.get(t) == c for t in d["text"]])
                if q.any():
                    a1.append(pct(d["stage1"][q] == "OOS"))
                    a2.append(pct(final[q] == "OOS"))
            by_intent[c] = {"classifier_accuracy": stats(s1), "cascade_accuracy": stats(acc),
                            "false_rejection": stats(rej), "escalated": stats(esc_)}
            by_mimic[c] = {"classifier_rejection": stats(a1), "cascade_rejection": stats(a2)}
        chosen = {s: gates[s][n] for s in seeds}
        res["detail"][n] = {"inscope_by_intent": by_intent, "adversarial_by_mimicked_intent": by_mimic,
                            "examples": {k: examples(data, chosen, k, args.examples) for k in
                                         ("valid_request_broken_by_llm", "oos_rejection_undone_by_llm",
                                          "oos_missed_by_cascade", "oos_recovered_by_llm")}}
    keep = {(s, i): data[s]["llm"][i] for s in seeds for i in range(len(data[s]["text"]))}
    meta = {(s, i): (data[s]["group"][i], data[s]["gold"][i]) for s in seeds for i in range(len(data[s]["text"]))}
    return res, (keep, meta)


def compare(a, b):
    keys = sorted(set(a[0]) & set(b[0]))
    out = {}
    for g in GROUPS:
        k = [x for x in keys if a[1][x][0] == g]
        if not k:
            continue
        x = np.array([a[0][i] == a[1][i][1] for i in k])
        y = np.array([b[0][i] == b[1][i][1] for i in k])
        out[g] = {"answers": len(k), "both_correct": pct(x & y), "only_first": pct(x & ~y), "only_second": pct(~x & y),
                  "both_wrong": pct(~x & ~y), "same_label": pct(np.array([a[0][i] == b[0][i] for i in k]))}
    return out


def identity(url, names):
    out = {}
    for n in names:
        try:
            r = post(url + "/api/show", {"model": n})
            info = r.get("model_info", {})
            out[n] = {"details": r.get("details"), "architecture": info.get("general.architecture"),
                      "name": info.get("general.basename") or info.get("general.name"),
                      "size": info.get("general.size_label"), "parameters": info.get("general.parameter_count")}
        except Exception as e:
            out[n] = {"error": str(e)[:200]}
    for p in sorted(OUT.glob("show_*.txt")) + sorted(OUT.glob("ollama_list.txt")):
        out[p.name] = p.read_text(encoding="utf-8", errors="replace")[:1500]
    return out


def cell(s):
    return "–" if s is None else f"{s['mean']:.1f} ± {s['sd']:.1f}"


def markdown(report):
    lines = ["# End-to-end cascade results", ""]
    for n, v in report["models"].items():
        if "." in n and n.endswith(".txt"):
            continue
        lines.append(f"- Ollama `{n}`: architecture {v.get('architecture')}, {v.get('size')}, {v.get('error', 'ok')}")
    lines.append("")
    cols = [("inscope_accuracy", "Valid accuracy"), ("inscope_false_rejection", "Valid rejected"),
            ("inscope_invalid", "Valid invalid"), ("inscope_escalated", "Valid escalated"), ("gen_rejection", "Gen"),
            ("reddit_rejection", "Reddit"), ("adv_rejection", "Adv"), ("oos_rejection_undone", "OOS undone")]
    for tag, r in report["runs"].items():
        lines += [f"## {tag}", "", f"Answers: {r['answers']}; complete seeds: {r['complete_seeds']}"]
        if "error" in r:
            lines += [f"**{r['error']}**", ""]
            continue
        lines += [f"LLM time, ms: median {r['llm_ms']['p50']}, 95th percentile {r['llm_ms']['p95']}; "
                  f"invalid answers {r['llm_invalid_percent']} %", "",
                  "| Gate | " + " | ".join(c for _, c in cols) + " |", "|" + "---|" * (len(cols) + 1)]
        for g in MAIN_GATES:
            if g in r["gates"]:
                lines.append(f"| {g} | " + " | ".join(cell(r["gates"][g][m]) for m, _ in cols) + " |")
        lines += ["", "Cascade minus classifier, percentage points [95 % CI]", "",
                  "| Gate | Valid accuracy | Gen | Reddit | Adv |", "|---|---|---|---|---|"]
        for g, d in r["cascade_minus_classifier"].items():
            lines.append(f"| {g} | " + " | ".join(
                f"{d[m]['diff']:+.1f} [{d[m]['ci95'][0]:+.1f}; {d[m]['ci95'][1]:+.1f}]"
                for m in ("inscope_accuracy", "gen_rejection", "reddit_rejection", "adv_rejection")) + " |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--models", nargs="+", default=["qwen3:14b", "qwen2.5:32b", "qwen2.5:7b"])
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--examples", type=int, default=25)
    args = ap.parse_args()
    files = sorted(OUT.glob("raw_*.jsonl"))
    if not files:
        raise SystemExit(f"no raw_*.jsonl files in {OUT}")
    aliases = load_prompts()[2]
    rng = np.random.default_rng(42)
    with np.load(ROOT / "results" / "revision4" / "logits_cache.npz") as f:
        store = {k: f[k] for k in f.files}
    report = {"models": identity(args.url.rstrip("/"), args.models), "bootstrap": args.bootstrap,
              "sd": "population", "runs": {}, "llm_comparison": {}}
    kept = {}
    for p in files:
        tag = p.stem[4:]
        key = tag.split("_", 1)[0]
        print(f"analysing {p.name}")
        report["runs"][tag], k = analyse(p, key, store, aliases, args, rng)
        if k:
            kept[tag] = k
    tags = list(kept)
    for i, a in enumerate(tags):
        for b in tags[i + 1:]:
            if a.split("_", 1)[0] == b.split("_", 1)[0]:
                report["llm_comparison"][f"{a} vs {b}"] = compare(kept[a], kept[b])
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    text = markdown(report)
    (OUT / "report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"copy: {OUT / 'report.json'} and {OUT / 'report.md'}")


if __name__ == "__main__":
    main()
