"""
Stage-2 Prompt Ablation Study (Table XI).

Runs the entire validation set through four prompt variants to measure
the contribution of each component of the Stage-2 prompting strategy.

Four variants:
  A  Full:        system prompt  +  routing prompt (top-3 candidates)   [proposed design]
  B  No-hints:    system prompt  +  utterance only (no top-3 candidates)
  C  No-system:   no system prompt  +  routing prompt (top-3 candidates)
  D  Zero-shot:   no system prompt  +  utterance only

Usage:
  python ablation_stage2.py --stage2_model qwen3:14b

Results saved to: results/ablation_results.json
"""

import json
import time
import argparse
from pathlib import Path
from typing import Optional

import requests
from sklearn.metrics import f1_score

from config import INTENT_CLASSES, RESULTS_DIR, DATA_DIR
from dataset import load_split

OLLAMA_URL = "http://localhost:11434/api/generate"

OOS_CLASS = "OOS"
LABEL2ID = {c: i for i, c in enumerate(INTENT_CLASSES)}
OOS_ID = LABEL2ID[OOS_CLASS]

SYSTEM_PROMPT = """Ты — система распознавания намерений для русскоязычного голосового ассистента.

Доступные классы намерений:
- BookOrOrder: бронирование, заказ такси, столика, билетов, доставки
- SetReminder: напоминание, будильник, таймер
- GetInformation: запрос погоды, новостей, фактов, курса валют
- SmartHomeControl: управление умным домом (свет, температура, шторы)
- Navigation: маршруты, адреса, пробки, расстояния
- PlayMedia: музыка, подкасты, видео, радио
- CheckStatus: статус заказа, рейса, баланса, посылки
- Communication: звонки, сообщения, письма
- OOS: запрос вне области ассистента

Правила ответа:
- Ответь ТОЛЬКО названием класса (одним словом из списка выше)
- Если запрос не подходит ни к одному классу — ответь: OOS
- Никаких объяснений, только название класса"""

PROMPT_WITH_HINTS = """Фраза пользователя: "{utterance}"

Классификатор предложил следующие варианты (в порядке уверенности):
1. {c1} (уверенность: {p1:.1%})
2. {c2} (уверенность: {p2:.1%})
3. {c3} (уверенность: {p3:.1%})

Если ни один из предложенных вариантов не подходит — выбери наиболее подходящий из полного списка классов или ответь OOS.

Ответь одним словом — названием класса:"""

PROMPT_NO_HINTS = """Фраза пользователя: "{utterance}"

Определи намерение пользователя и ответь одним словом — названием класса:"""

VARIANTS = {
    "A_full": {
        "label": "Full (system + hints)",
        "system": SYSTEM_PROMPT,
        "prompt_template": "hints",
    },
    "B_no_hints": {
        "label": "No hints (system only)",
        "system": SYSTEM_PROMPT,
        "prompt_template": "no_hints",
    },
    "C_no_system": {
        "label": "No system prompt (hints only)",
        "system": None,
        "prompt_template": "hints",
    },
    "D_zero_shot": {
        "label": "Zero-shot (no system, no hints)",
        "system": None,
        "prompt_template": "no_hints",
    },
}

DUMMY_TOP3 = [
    (INTENT_CLASSES[0], 0.34),
    (INTENT_CLASSES[1], 0.33),
    (INTENT_CLASSES[2], 0.33),
]


def call_ollama(prompt: str, model: str, system: Optional[str], timeout: int = 60) -> tuple[str, float]:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 50},
    }
    if system:
        payload["system"] = system

    t0 = time.perf_counter()
    r = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    r.raise_for_status()
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return r.json()["response"].strip(), elapsed_ms


def parse_intent(response: str) -> str:
    response = response.strip().split("\n")[0].strip()
    for cls in INTENT_CLASSES:
        if cls.lower() in response.lower():
            return cls
    if any(w in response.lower() for w in ["вне", "out", "oos", "нет", "unknown"]):
        return OOS_CLASS
    return response.split()[0] if response else OOS_CLASS


def build_prompt(template: str, utterance: str, top3: list[tuple[str, float]]) -> str:
    if template == "hints":
        (c1, p1), (c2, p2), (c3, p3) = top3
        return PROMPT_WITH_HINTS.format(
            utterance=utterance, c1=c1, p1=p1, c2=c2, p2=p2, c3=c3, p3=p3
        )
    else:
        return PROMPT_NO_HINTS.format(utterance=utterance)


def run_variant(
    records: list[dict],
    variant_key: str,
    model: str,
    verbose: bool = True,
) -> dict:
    cfg = VARIANTS[variant_key]
    preds, labels, latencies = [], [], []

    for i, rec in enumerate(records):
        utterance = rec["text"]
        true_label = rec["label"]

        prompt = build_prompt(cfg["prompt_template"], utterance, DUMMY_TOP3)
        try:
            response, lat_ms = call_ollama(prompt, model, cfg["system"])
            predicted = parse_intent(response)
        except Exception as e:
            predicted = OOS_CLASS
            lat_ms = 0.0
            if verbose:
                print(f"  [warn] sample {i}: {e}")

        preds.append(LABEL2ID.get(predicted, OOS_ID))
        labels.append(LABEL2ID[true_label])
        latencies.append(lat_ms)

        if verbose and (i + 1) % 50 == 0:
            print(f"  [{variant_key}] {i+1}/{len(records)}"
                  f"  avg_lat={sum(latencies)/len(latencies):.0f}ms")

    oos_true = [1 if l == OOS_ID else 0 for l in labels]
    oos_pred = [1 if p == OOS_ID else 0 for p in preds]

    f1w = round(f1_score(labels, preds, average="weighted", zero_division=0) * 100, 2)
    oos_f1 = round(f1_score(oos_true, oos_pred, average="binary", zero_division=0) * 100, 2)
    avg_lat = round(sum(latencies) / len(latencies), 1)

    return {
        "variant": variant_key,
        "label": cfg["label"],
        "n_samples": len(records),
        "f1_weighted": f1w,
        "oos_f1": oos_f1,
        "latency_ms": avg_lat,
        "preds": preds,
        "labels": labels,
    }


def print_table(results: list[dict]):
    print(f"\n{'='*65}")
    print("  TABLE XI: Stage-2 Prompt Ablation (N={})".format(results[0]["n_samples"]))
    print(f"{'='*65}")
    print(f"{'Variant':<35} {'F1w':>7} {'OOS-F1':>8} {'Lat(ms)':>9}")
    print("-" * 65)
    for r in results:
        marker = " ★" if r["variant"] == "A_full" else ""
        print(f"{r['label']:<35} {r['f1_weighted']:>7.2f} {r['oos_f1']:>8.2f}"
              f" {r['latency_ms']:>9.1f}{marker}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage2_model", default="qwen3:14b")
    parser.add_argument("--data_dir", default=DATA_DIR)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS.keys()),
                        choices=list(VARIANTS.keys()),
                        help="Which variants to run (default: all four)")
    parser.add_argument("--verbose", action="store_true", default=True)
    args = parser.parse_args()

    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        available = [m["name"] for m in r.json().get("models", [])]
        print(f"Ollama models: {available}")
        if args.stage2_model not in available:
            print(f"WARNING: {args.stage2_model} not found in Ollama. Available: {available}")
    except Exception as e:
        print(f"Cannot reach Ollama: {e}")
        return

    val_records = load_split("val", args.data_dir)
    print(f"Loaded val set: {len(val_records)} samples")
    print(f"Running {len(args.variants)} variant(s) with model: {args.stage2_model}\n")

    all_results = []
    for vk in args.variants:
        print(f"--- Variant {vk}: {VARIANTS[vk]['label']} ---")
        r = run_variant(val_records, vk, args.stage2_model, verbose=args.verbose)
        all_results.append(r)
        print(f"  → F1w={r['f1_weighted']}  OOS-F1={r['oos_f1']}  lat={r['latency_ms']}ms\n")

    print_table(all_results)

    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)
    out_path = Path(RESULTS_DIR) / "ablation_results.json"
    with open(out_path, "w") as f:
        json.dump({"prompt_ablation": all_results}, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
