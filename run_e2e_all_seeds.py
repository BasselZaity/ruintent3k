from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results" / "e2e"
CLASSES = ["BookOrOrder", "SetReminder", "GetInformation", "SmartHomeControl", "Navigation",
           "PlayMedia", "CheckStatus", "Communication", "OOS"]
OOS = CLASSES.index("OOS")
SEEDS = [42, 7, 13, 21, 99]
GROUPS = ["inscope", "gen", "reddit", "adv"]


def jload(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def softmax(z, t=1.0):
    z = z / t
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def neg_energy(z):
    m = z.max(1)
    return m + np.log(np.exp(z - m[:, None]).sum(1))


def load_prompts():
    src = (ROOT / "run_cascade_oos.py").read_text(encoding="utf-8")
    ns = {}
    for name in ("SYSTEM_PROMPT", "PROMPT_TEMPLATE"):
        i = src.index(name + " =")
        j = src.index('"""', src.index('"""', i) + 3) + 3
        exec(src[i:j], ns)
    i = src.index("RU_ALIASES =")
    exec(src[i:src.index("}", i) + 1], ns)
    return ns["SYSTEM_PROMPT"], ns["PROMPT_TEMPLATE"], ns["RU_ALIASES"]


def parse(raw, aliases):
    txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    hits = [c for c in CLASSES if re.search(r"\b" + re.escape(c) + r"\b", txt, re.IGNORECASE)]
    if len(hits) == 1:
        return hits[0]
    if hits:
        return "INVALID"
    low = txt.lower().replace(" ", "").replace("-", "")
    found = {v for k, v in aliases.items() if k in low}
    return found.pop() if len(found) == 1 else "INVALID"


def post(url, payload):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def ask(args, system, prompt):
    start = time.perf_counter()
    if args.api == "ollama":
        payload = {"model": args.llm, "system": system, "prompt": prompt + " /no_think", "stream": False,
                   "think": False, "options": {"temperature": 0.0, "num_predict": 50}}
        try:
            raw = post(args.url + "/api/generate", payload)["response"]
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise
            payload.pop("think")
            raw = post(args.url + "/api/generate", payload)["response"]
    else:
        payload = {"model": args.llm, "temperature": 0.0, "max_tokens": 50,
                   "chat_template_kwargs": {"enable_thinking": False},
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        raw = post(args.url + "/v1/chat/completions", payload)["choices"][0]["message"]["content"] or ""
    return raw, (time.perf_counter() - start) * 1000


def load_items(store, key, seed):
    test = jload(DATA / "test.json")
    keep = {r["test_index"] for r in jload(ROOT / "test_filtered_cos08.json")}
    items = []
    zt = store[f"{key}__{seed}__test"]
    for i, r in enumerate(test):
        if r["label"] != "OOS":
            items.append({"group": "inscope", "text": r["text"], "gold": r["label"], "filtered": i in keep, "z": zt[i]})
    for g, name in (("gen", "OOS"), ("reddit", "OOS_reddit"), ("adv", "OOS_adversarial")):
        for r, z in zip(jload(DATA / "test" / f"{name}.json"), store[f"{key}__{seed}__{g}"], strict=True):
            items.append({"group": g, "text": r["text"], "gold": "OOS", "filtered": True, "z": z})
    return items


def collect(args, store, tag):
    system, template, aliases = load_prompts()
    path = OUT / f"raw_{args.key}_{tag}.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[(r["seed"], r["idx"])] = r
    jobs = []
    for seed in args.seeds:
        temp = float(store[f"{args.key}__{seed}__T"][0])
        for idx, it in enumerate(load_items(store, args.key, seed)):
            if (seed, idx) in done:
                continue
            p = softmax(it["z"][None], temp)[0]
            top = p.argsort()[::-1][:3]
            fill = {"utterance": it["text"]}
            for n, j in enumerate(top, 1):
                fill[f"c{n}"], fill[f"p{n}"] = CLASSES[j], float(p[j])
            jobs.append((seed, idx, it, template.format(**fill)))
    print(f"{len(done)} answers saved, {len(jobs)} to request")
    if not jobs:
        return done
    ask(args, system, "Фраза пользователя: \"привет\"")

    def work(job):
        seed, idx, it, prompt = job
        raw, ms = ask(args, system, prompt)
        return {"seed": seed, "idx": idx, "group": it["group"], "text": it["text"], "gold": it["gold"],
                "raw": raw, "label": parse(raw, aliases), "ms": round(ms, 1)}

    with path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
        for n, r in enumerate(pool.map(work, jobs), 1):
            done[(r["seed"], r["idx"])] = r
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"{n}/{len(jobs)}")
    return done


def build_gates(store, key, seed):
    temp = float(store[f"{key}__{seed}__T"][0])
    zv = store[f"{key}__{seed}__val"]
    yv = np.array([CLASSES.index(r["label"]) for r in jload(DATA / "val.json")])
    scores = np.sort(1 - softmax(zv)[np.arange(len(yv)), yv])
    n = len(scores)
    is_oos = lambda z: z.argmax(1) == OOS
    gates = {"classifier_only": lambda z: np.zeros(len(z), bool), "llm_only": lambda z: np.ones(len(z), bool)}
    for t in (0.5, 0.6, 0.7, 0.75, 0.8, 0.9):
        gates[f"fixed_{t}"] = lambda z, t=t: softmax(z, temp).max(1) < t
    gates["fixed_0.99_raw+oos"] = lambda z: (softmax(z).max(1) < 0.99) | is_oos(z)
    for a in (0.05, 0.10, 0.15, 0.20):
        thr = 1 - scores[min(int(np.ceil((n + 1) * (1 - a))), n) - 1]
        gates[f"calibrated_{a:.2f}"] = lambda z, thr=thr: (softmax(z).max(1) < thr) | is_oos(z)
        cut = np.quantile(neg_energy(zv[yv != OOS]), a)
        gates[f"energy_{a:.2f}"] = lambda z, cut=cut: (neg_energy(z) < cut) | is_oos(z)
    return gates


def evaluate(args, store, answers):
    rows = []
    for seed in args.seeds:
        items = load_items(store, args.key, seed)
        z = np.stack([i["z"] for i in items])
        group = np.array([i["group"] for i in items])
        gold = np.array([i["gold"] for i in items])
        filt = np.array([i["filtered"] for i in items])
        stage1 = np.array(CLASSES)[z.argmax(1)]
        llm = np.array([answers[(seed, i)]["label"] for i in range(len(items))])
        ms = np.array([answers[(seed, i)]["ms"] for i in range(len(items))])
        for name, gate in build_gates(store, args.key, seed).items():
            esc = gate(z)
            final = np.where(esc, llm, stage1)
            ins = group == "inscope"
            row = {"gate": name, "seed": seed,
                   "inscope_accuracy": (final == gold)[ins].mean(),
                   "inscope_accuracy_filtered": (final == gold)[ins & filt].mean(),
                   "inscope_false_rejection": (final == "OOS")[ins].mean(),
                   "inscope_misrouted": ((final != gold) & (final != "OOS") & (final != "INVALID"))[ins].mean(),
                   "inscope_invalid": (final == "INVALID")[ins].mean(),
                   "inscope_escalated": esc[ins].mean()}
            for g in GROUPS[1:]:
                row[f"{g}_recall"] = (final == "OOS")[group == g].mean()
                row[f"{g}_invalid"] = (final == "INVALID")[group == g].mean()
                row[f"{g}_escalated"] = esc[group == g].mean()
            row = {k: v if k in ("gate", "seed") else round(float(v) * 100, 2) for k, v in row.items()}
            if esc.any():
                row["llm_ms_p50"], row["llm_ms_p95"] = (round(float(v), 1) for v in np.percentile(ms[esc], [50, 95]))
            rows.append(row)
    summary = {}
    for name in dict.fromkeys(r["gate"] for r in rows):
        sel = [r for r in rows if r["gate"] == name]
        summary[name] = {k: {"mean": round(float(np.mean([r[k] for r in sel])), 2),
                             "sd": round(float(np.std([r[k] for r in sel], ddof=1)), 2) if len(sel) > 1 else None}
                         for k in sel[0] if k not in ("gate", "seed")}
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="qwen3:14b")
    ap.add_argument("--key", default="labse", choices=["labse", "rubert", "xlmr", "mbert"])
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--api", default="ollama", choices=["ollama", "openai"])
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "results" / "revision4" / "logits_cache.npz") as f:
        store = {k: f[k] for k in f.files if k.startswith(args.key + "__")}
    tag = re.sub(r"[^A-Za-z0-9]+", "_", args.llm)
    answers = collect(args, store, tag)
    rows, summary = evaluate(args, store, answers)
    meta = {"llm": args.llm, "classifier": args.key, "seeds": args.seeds, "api": args.api, "workers": args.workers}
    out = OUT / f"summary_{args.key}_{tag}.json"
    out.write_text(json.dumps({"meta": meta, "summary": summary, "per_seed": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    cols = ["inscope_accuracy", "inscope_false_rejection", "inscope_escalated", "gen_recall", "reddit_recall", "adv_recall"]
    print(f"{'gate':22}" + "".join(f"{c.replace('inscope', 'in'):>21}" for c in cols))
    for name, s in summary.items():
        print(f"{name:22}" + "".join(f"{s[c]['mean']:>21}" for c in cols))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
