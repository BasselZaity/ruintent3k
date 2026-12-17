from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import BASELINES, INTENT_CLASSES, NUM_CLASSES
from model import TransformerClassifier

DATA = ROOT / "data"
MODELS = ROOT / "saved_models"
OUT = ROOT / "results" / "revision4"
OUT.mkdir(parents=True, exist_ok=True)

KEYS = ["labse", "rubert", "xlmr", "mbert", "distilbert", "minilm"]
SEEDS = [42, 7, 13, 21, 99]
L2I = {c: i for i, c in enumerate(INTENT_CLASSES)}
OOS = L2I["OOS"]
DEV = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
TAUS = [0.5, 0.6, 0.7, 0.75, 0.8, 0.9]
ALPHAS = [0.05, 0.10, 0.15, 0.20]
OLLAMA = "http://localhost:11434"


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def jsave(obj, name):
    p = OUT / name
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {p}")


def load_sets():
    test = jload(DATA / "test.json")
    val = jload(DATA / "val.json")
    tiers = {
        "gen": jload(DATA / "test" / "OOS.json"),
        "reddit": jload(DATA / "test" / "OOS_reddit.json"),
        "adv": jload(DATA / "test" / "OOS_adversarial.json"),
    }
    return test, val, tiers


def wf1(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    cm = np.bincount(y * NUM_CLASSES + p, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)
    tp = np.diag(cm).astype(float)
    support = cm.sum(1)
    pred = cm.sum(0)
    denom = support + pred
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return float((f1 * support).sum() / max(support.sum(), 1) * 100)


def oosf1(y, p):
    return f1_score((np.asarray(y) == OOS).astype(int), (np.asarray(p) == OOS).astype(int), zero_division=0) * 100


@torch.no_grad()
def logits_for(model, tok, texts, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], max_length=64, padding="max_length", truncation=True, return_tensors="pt").to(DEV)
        out.append(model(enc["input_ids"], enc["attention_mask"], calibrate=False).float().cpu().numpy())
    return np.concatenate(out)


def load_ckpt(key, seed):
    path = MODELS / f"{key}_seed{seed}.pt"
    if not path.exists():
        return None, None, None
    try:
        ck = torch.load(str(path), map_location=DEV, weights_only=False)
    except TypeError:
        ck = torch.load(str(path), map_location=DEV)
    mid = ck.get("model_id", BASELINES[key])
    m = TransformerClassifier(mid, num_classes=NUM_CLASSES).to(DEV)
    missing, unexpected = m.load_state_dict(ck["state_dict"], strict=False)
    bad = [k for k in missing if not k.startswith("temperature")]
    if bad or unexpected:
        raise RuntimeError(f"{path}: state_dict mismatch missing={bad[:5]} unexpected={list(unexpected)[:5]}")
    m.eval()
    return m, AutoTokenizer.from_pretrained(mid), float(ck.get("temperature", 1.0))


def softmax(z, T=1.0):
    z = z / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def cache_logits():
    cache = OUT / "logits_cache.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if z.files:
            return {k: z[k] for k in z.files}
        cache.unlink()
    found = sorted(MODELS.glob("*_seed*.pt")) if MODELS.exists() else []
    if not found:
        sys.exit(f"No checkpoints found in {MODELS}. Copy the 30 files <model>_seed<seed>.pt "
                 f"(models: {', '.join(KEYS)}; seeds: {SEEDS}) into that folder first.")
    test, val, tiers = load_sets()
    store = {}
    for key in KEYS:
        for seed in SEEDS:
            m, tok, T = load_ckpt(key, seed)
            if m is None:
                print(f"MISSING checkpoint saved_models/{key}_seed{seed}.pt")
                continue
            t0 = time.time()
            store[f"{key}__{seed}__test"] = logits_for(m, tok, [r["text"] for r in test])
            store[f"{key}__{seed}__val"] = logits_for(m, tok, [r["text"] for r in val])
            for name, recs in tiers.items():
                store[f"{key}__{seed}__{name}"] = logits_for(m, tok, [r["text"] for r in recs])
            store[f"{key}__{seed}__T"] = np.array([T])
            print(f"{key} seed {seed}: done in {time.time() - t0:.0f}s (T={T:.4f})")
            del m
    if not store:
        sys.exit("No checkpoint could be loaded; nothing cached.")
    np.savez(cache, **store)
    return store


def part_stage1():
    store = cache_logits()
    test, _, _ = load_sets()
    y = np.array([L2I[r["label"]] for r in test])
    filt = jload(ROOT / "test_filtered_cos08.json")
    fidx = np.array([r["test_index"] for r in filt])
    excl = {r["test_index"] for r in jload(ROOT / "test_exclusion_label_conflicts.json")}
    keep = np.array([i for i in range(len(test)) if i not in excl])
    counts = {c: int((y[fidx] == L2I[c]).sum()) for c in INTENT_CLASSES}
    res = {"filtered_n": int(len(fidx)), "filtered_class_counts": counts, "excluded_n": len(excl), "models": {}}
    preds = {}
    for key in KEYS:
        rows = []
        for seed in SEEDS:
            k = f"{key}__{seed}__test"
            if k not in store:
                continue
            p = store[k].argmax(1)
            preds[(key, seed)] = p
            rows.append({"seed": seed,
                         "wf1_full": wf1(y, p), "oosf1_full": oosf1(y, p),
                         "wf1_filtered": wf1(y[fidx], p[fidx]), "oosf1_filtered": oosf1(y[fidx], p[fidx]),
                         "wf1_excl_conflicts": wf1(y[keep], p[keep])})
        if not rows:
            continue
        agg = {}
        for m in ["wf1_full", "oosf1_full", "wf1_filtered", "oosf1_filtered", "wf1_excl_conflicts"]:
            v = np.array([r[m] for r in rows])
            agg[m] = {"mean": round(float(v.mean()), 2), "sd_sample": round(float(v.std(ddof=1)), 2) if len(v) > 1 else None,
                      "sd_pop": round(float(v.std()), 2)}
        res["models"][key] = {"n_seeds": len(rows), "per_seed": rows, "summary": agg}
    rng = np.random.default_rng(0)
    for subset_name, idx in [("full", np.arange(len(y))), ("filtered", fidx)]:
        yy = y[idx]
        draws = rng.integers(0, len(idx), size=(2000, len(idx)))
        boots = {}
        for key in KEYS:
            ps = [preds[(key, s)][idx] for s in SEEDS if (key, s) in preds]
            if len(ps) == len(SEEDS):
                boots[key] = np.array([np.mean([wf1(yy[d], p[d]) for p in ps]) for d in draws])
        comp = {}
        if "labse" in boots:
            raw = {}
            for key in KEYS[1:]:
                if key in boots:
                    diff = boots["labse"] - boots[key]
                    raw[key] = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
                    comp[key] = {"diff_ci95": [round(float(np.percentile(diff, 2.5)), 2), round(float(np.percentile(diff, 97.5)), 2)], "p": round(float(raw[key]), 4)}
            order = sorted(raw, key=raw.get)
            prev = 0.0
            for i, k in enumerate(order):
                adj = min(1.0, max(prev, raw[k] * (len(order) - i)))
                prev = adj
                comp[k]["p_holm"] = round(float(adj), 4)
        res[f"bootstrap_labse_vs_{subset_name}"] = comp
    jsave(res, "stage1_filtered_and_bootstrap.json")
    print(json.dumps({k: v["summary"] for k, v in res["models"].items()}, indent=1))
    print("filtered class counts:", counts)


def conformal_qhat(val_probs, yv, alpha):
    s = 1 - val_probs[np.arange(len(yv)), yv]
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(s)[min(k, n) - 1])


def need(store, key, seed):
    if f"{key}__{seed}__T" not in store:
        sys.exit(f"saved_models/{key}_seed{seed}.pt was not loaded; this part needs it.")


def part_gates(key="labse", seed=7):
    store = cache_logits()
    need(store, key, seed)
    test, val, tiers = load_sets()
    yt = np.array([L2I[r["label"]] for r in test])
    yv = np.array([L2I[r["label"]] for r in val])
    T = float(store[f"{key}__{seed}__T"][0])
    groups = {"inscope": store[f"{key}__{seed}__test"][yt != OOS],
              "gen": store[f"{key}__{seed}__gen"],
              "reddit": store[f"{key}__{seed}__reddit"],
              "adv": store[f"{key}__{seed}__adv"]}
    res = {"model": f"{key}_seed{seed}", "temperature": T, "min_pstar_scaled": {}, "min_pstar_raw": {}, "stage1_misses": {}, "fixed": [], "conformal": []}
    for g, z in groups.items():
        res["min_pstar_scaled"][g] = round(float(softmax(z, T).max(1).min()), 4)
        res["min_pstar_raw"][g] = round(float(softmax(z).max(1).min()), 4)
        if g != "inscope":
            res["stage1_misses"][g] = int((z.argmax(1) != OOS).sum())

    def summarize(esc_fn):
        row = {}
        for g, z in groups.items():
            esc = esc_fn(z)
            row[f"{g}_esc_%"] = round(float(esc.mean() * 100), 2)
            row[f"{g}_esc_n"] = int(esc.sum())
            if g != "inscope":
                miss = z.argmax(1) != OOS
                row[f"{g}_misses_escalated"] = f"{int((esc & miss).sum())}/{int(miss.sum())}"
        return row

    for tau in TAUS:
        r = summarize(lambda z, tau=tau: softmax(z, T).max(1) < tau)
        r["tau_scaled"] = tau
        res["fixed"].append(r)
    for tau in TAUS:
        r = summarize(lambda z, tau=tau: softmax(z).max(1) < tau)
        r["tau_raw"] = tau
        res["fixed"].append(r)
    vp = softmax(store[f"{key}__{seed}__val"])
    for a in ALPHAS:
        q = conformal_qhat(vp, yv, a)
        thr = 1 - q

        def esc(z, thr=thr):
            p = softmax(z)
            sets = p >= thr
            n_in = sets.sum(1)
            return (n_in != 1) | sets[:, OOS]

        r = summarize(esc)
        r.update({"alpha": a, "q_hat": round(q, 5), "tau_conf_raw": round(thr, 5)})
        res["conformal"].append(r)
    jsave(res, "gates_per_tier.json")
    for r in res["fixed"] + res["conformal"]:
        print({k: v for k, v in r.items() if k.endswith(("misses_escalated", "inscope_esc_%")) or k in ("tau_scaled", "tau_raw", "alpha")})


SYSTEM_PROMPT = None
PROMPT_TEMPLATE = None


def load_prompts():
    global SYSTEM_PROMPT, PROMPT_TEMPLATE
    src = (ROOT / "run_cascade_oos.py").read_text(encoding="utf-8")
    ns = {}
    for name in ("SYSTEM_PROMPT", "PROMPT_TEMPLATE", "RU_ALIASES"):
        i = src.index(name + " =")
        j = src.index('"""', src.index('"""', i) + 3) + 3 if name != "RU_ALIASES" else src.index("}", i) + 1
        exec(src[i:j], ns)
    SYSTEM_PROMPT, PROMPT_TEMPLATE = ns["SYSTEM_PROMPT"], ns["PROMPT_TEMPLATE"]
    return ns["RU_ALIASES"]


def strict_parse(raw, aliases):
    import re
    txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    hits = [c for c in INTENT_CLASSES if re.search(r"\b" + re.escape(c) + r"\b", txt, re.IGNORECASE)]
    if len(hits) == 1:
        return hits[0], "valid"
    if len(hits) > 1:
        return "INVALID", "multiple_labels"
    low = txt.lower().replace(" ", "").replace("-", "")
    al = {v for k, v in aliases.items() if k in low}
    if len(al) == 1:
        return al.pop(), "valid_alias"
    return "INVALID", "empty" if not txt else "no_label"


def call_llm(model, utt, top3):
    import requests
    (c1, p1), (c2, p2), (c3, p3) = top3
    prompt = PROMPT_TEMPLATE.format(utterance=utt, c1=c1, p1=p1, c2=c2, p2=p2, c3=c3, p3=p3)
    payload = {"model": model, "prompt": prompt + " /no_think", "system": SYSTEM_PROMPT, "stream": False,
               "think": False, "options": {"temperature": 0.0, "num_predict": 50}}
    t0 = time.perf_counter()
    r = requests.post(OLLAMA + "/api/generate", json=payload, timeout=300)
    if r.status_code == 400 and "think" in r.text:
        payload.pop("think")
        r = requests.post(OLLAMA + "/api/generate", json=payload, timeout=300)
    r.raise_for_status()
    return r.json().get("response", ""), (time.perf_counter() - t0) * 1000


def part_stage2(llm, alpha=0.05, key="labse", seed=7, limit_inscope=None):
    import requests
    aliases = load_prompts()
    store = cache_logits()
    need(store, key, seed)
    test, val, tiers = load_sets()
    yt = np.array([L2I[r["label"]] for r in test])
    yv = np.array([L2I[r["label"]] for r in val])
    T = float(store[f"{key}__{seed}__T"][0])
    thr = 1 - conformal_qhat(softmax(store[f"{key}__{seed}__val"]), yv, alpha)
    items = []
    zt = store[f"{key}__{seed}__test"]
    for i, r in enumerate(test):
        if yt[i] != OOS:
            items.append(("inscope", r, zt[i]))
    for g in ("gen", "reddit", "adv"):
        for r, z in zip(tiers[g], store[f"{key}__{seed}__{g}"]):
            items.append((g, r, z))
    ver = requests.get(OLLAMA + "/api/version", timeout=10).json().get("version")
    call_llm(llm, "привет", [("OOS", 0.5), ("GetInformation", 0.3), ("Communication", 0.2)])
    log = []
    for g, r, z in items:
        p_raw, p_sc = softmax(z[None])[0], softmax(z[None], T)[0]
        s1 = int(p_raw.argmax())
        sets = p_raw >= thr
        escalate = bool(sets.sum() != 1 or sets[OOS])
        miss = g != "inscope" and s1 != OOS
        rec = {"group": g, "text": r["text"], "gold": r["label"], "stage1": INTENT_CLASSES[s1],
               "p_raw": round(float(p_raw.max()), 5), "escalated_conformal": escalate, "stage1_miss": miss}
        if escalate or miss:
            top = p_sc.argsort()[::-1][:3]
            raw, ms = call_llm(llm, r["text"], [(INTENT_CLASSES[j], float(p_sc[j])) for j in top])
            lab, kind = strict_parse(raw, aliases)
            rec.update({"llm_raw": raw, "llm_label": lab, "parse": kind, "latency_ms": round(ms, 1)})
        log.append(rec)
        print(f"{g:8s} esc={int(escalate)} miss={int(miss)} -> {rec.get('llm_label', '-'):16s} | {r['text'][:50]}")

    def final(rec):
        if rec["escalated_conformal"]:
            return rec["llm_label"]
        return rec["stage1"]

    summary = {"llm": llm, "ollama_version": ver, "alpha": alpha, "tau_conf_raw": round(thr, 5),
               "host": {"platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
                        "python": platform.python_version(), "torch": torch.__version__, "device": str(DEV)},
               "end_to_end": {}, "oracle_conditional": {}}
    for g in ("inscope", "gen", "reddit", "adv"):
        R = [x for x in log if x["group"] == g]
        fin = [final(x) for x in R]
        e = {"n": len(R), "escalated": sum(x["escalated_conformal"] for x in R),
             "invalid_after_escalation": sum(1 for x in R if x["escalated_conformal"] and x["llm_label"] == "INVALID")}
        if g == "inscope":
            e["accuracy_%"] = round(100 * np.mean([f == x["gold"] for f, x in zip(fin, R)]), 2)
            e["false_OOS_%"] = round(100 * np.mean([f == "OOS" for f in fin]), 2)
            e["stage1_accuracy_%"] = round(100 * np.mean([x["stage1"] == x["gold"] for x in R]), 2)
        else:
            e["oos_recall_%"] = round(100 * np.mean([f == "OOS" for f in fin]), 2)
            e["stage1_oos_recall_%"] = round(100 * np.mean([x["stage1"] == "OOS" for x in R]), 2)
        summary["end_to_end"][g] = e
        if g != "inscope":
            M = [x for x in R if x["stage1_miss"]]
            summary["oracle_conditional"][g] = {
                "forwarded": len(M),
                "valid_OOS": sum(x["llm_label"] == "OOS" for x in M),
                "valid_inscope": sum(x["llm_label"] not in ("OOS", "INVALID") for x in M),
                "invalid": sum(x["llm_label"] == "INVALID" for x in M)}
    lats = np.array([x["latency_ms"] for x in log if "latency_ms" in x])
    if len(lats):
        summary["stage2_latency_ms"] = {k: round(float(np.percentile(lats, q)), 1) for k, q in (("p50", 50), ("p95", 95), ("p99", 99))}
    tag = llm.replace(":", "_").replace(".", "_")
    jsave({"summary": summary, "log": log}, f"stage2_end_to_end_{tag}_a{alpha}.json")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["stage1", "gates", "stage2"], required=True)
    ap.add_argument("--llm", default="qwen3:14b")
    ap.add_argument("--alpha", type=float, default=0.05)
    a = ap.parse_args()
    print(f"device={DEV} torch={torch.__version__} python={platform.python_version()}")
    if a.part == "stage1":
        part_stage1()
    elif a.part == "gates":
        part_gates()
    else:
        part_stage2(a.llm, a.alpha)
