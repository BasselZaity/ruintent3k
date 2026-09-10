"""
run_cascade_oos.py
==================
Measures how well the Stage-1 + Stage-2 cascade recovers OOS samples
that Stage-1 misses (slip-throughs), broken down by OOS subtype.

Stage-1: confidence-threshold or argmax OOS detection
Stage-2: LLM (Ollama) re-classifies Stage-1 slip-throughs

Usage:
    python3 run_cascade_oos.py
    python3 run_cascade_oos.py --model qwen3:14b --threshold 0.20

Output → results/extra/cascade_oos_recovery.json
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import torch
import numpy as np
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
import requests

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

from config import INTENT_CLASSES, STAGE1, MODELS_DIR, RESULTS_DIR, DATA_DIR
from dataset import IntentDataset, load_oos_combined
from model import CNNBiLSTMClassifier, TransformerClassifier

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABEL2ID = {c: i for i, c in enumerate(INTENT_CLASSES)}
ID2LABEL = {i: c for c, i in LABEL2ID.items()}
OOS_ID   = LABEL2ID["OOS"]
OLLAMA_URL = "http://localhost:11434/api/generate"

SYSTEM_PROMPT = """Ты — система распознавания намерений для русскоязычного голосового ассистента.

Доступные классы намерений (названия классов — на английском):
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
- Ответь ТОЛЬКО английским названием класса из списка выше (одним словом)
- Если запрос не подходит ни к одному классу — ответь: OOS
- Никаких объяснений, только название класса"""

PROMPT_TEMPLATE = """Фраза пользователя: "{utterance}"

Классификатор предложил следующие варианты (в порядке уверенности):
1. {c1} (уверенность: {p1:.1%})
2. {c2} (уверенность: {p2:.1%})
3. {c3} (уверенность: {p3:.1%})

Ответь одним словом — названием класса:"""

RU_ALIASES = {
    "букорордер": "BookOrOrder", "заказ": "BookOrOrder",
    "сетремайндер": "SetReminder", "напоминание": "SetReminder",
    "гетинформейшн": "GetInformation", "информация": "GetInformation",
    "смартхомеконтрол": "SmartHomeControl",
    "навигейшн": "Navigation", "навигация": "Navigation",
    "плеймедиа": "PlayMedia", "медиа": "PlayMedia",
    "чекстатус": "CheckStatus", "статус": "CheckStatus",
    "коммьюникейшн": "Communication",
}


def load_stage1(model_path):
    ckpt = torch.load(model_path, map_location=DEVICE, weights_only=False)
    state = ckpt["state_dict"]
    is_cnn = any(k.startswith("convs.") or k.startswith("bilstm.") for k in state)
    bert_name = STAGE1["bert_model"] if is_cnn else (ckpt.get("model_id") or STAGE1["bert_model"])
    model = (CNNBiLSTMClassifier() if is_cnn else TransformerClassifier(bert_name)).to(DEVICE)
    model.load_state_dict(state, strict=False)
    tau = ckpt.get("temperature", 1.0)
    model.temperature.data = torch.tensor([tau])
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(bert_name)
    return model, tokenizer


def stage1_infer(model, tokenizer, records, threshold):
    dataset = IntentDataset(records, tokenizer, STAGE1["max_len"])
    loader  = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    all_probs = []
    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            all_probs.extend(model.predict_proba(ids, mask).cpu().numpy())
    probs = np.array(all_probs)
    max_p = probs.max(axis=1)
    preds = [OOS_ID if max_p[i] < threshold else int(probs[i].argmax())
             for i in range(len(records))]
    return probs, preds


def parse_intent(response):
    response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()
    for cls in INTENT_CLASSES:
        if re.search(r"\b" + re.escape(cls) + r"\b", response, re.IGNORECASE):
            return cls
    if re.search(r"\b(вне|oos|unknown|другое)\b", response, re.IGNORECASE):
        return "OOS"
    low = response.lower().replace(" ", "").replace("-", "")
    for alias, cls in RU_ALIASES.items():
        if alias in low:
            return cls
    return "OOS"


def call_ollama(utterance, top3, model_name, timeout=60):
    (c1, p1), (c2, p2), (c3, p3) = top3
    prompt = PROMPT_TEMPLATE.format(utterance=utterance, c1=c1, p1=p1, c2=c2, p2=p2, c3=c3, p3=p3)
    payload = {
        "model": model_name,
        "prompt": prompt + " /no_think",
        "system": SYSTEM_PROMPT,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 50, "think": False},
    }
    t0 = time.perf_counter()
    r = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    r.raise_for_status()
    raw = r.json().get("response", "").strip()
    return parse_intent(raw), (time.perf_counter() - t0) * 1000


def run_cascade(records, stage1_probs, stage1_preds, stage2_model, source_name):
    slip_idx = [i for i, p in enumerate(stage1_preds) if p != OOS_ID]
    caught_s1 = len(records) - len(slip_idx)

    print(f"\n  [{source_name}] Stage-1 caught {caught_s1}/{len(records)} "
          f"({100*caught_s1/len(records):.1f}%), {len(slip_idx)} slip-throughs → Stage-2")

    s2_recovered = 0
    s2_details = []
    lats = []

    for i in slip_idx:
        rec  = records[i]
        probs = stage1_probs[i]
        top3_idx = probs.argsort()[::-1][:3]
        top3 = [(INTENT_CLASSES[j], float(probs[j])) for j in top3_idx]

        try:
            pred, lat = call_ollama(rec["text"], top3, stage2_model)
            lats.append(lat)
        except Exception as e:
            pred, lat = "OOS", 0.0
            print(f"    [warn] Ollama error on sample {i}: {e}")

        recovered = (pred == "OOS")
        if recovered:
            s2_recovered += 1

        s2_details.append({
            "text":      rec["text"],
            "stage2":    pred,
            "recovered": recovered,
            "lat_ms":    round(lat, 1),
            "mimics":    rec.get("mimics"),
        })
        print(f"    {'✓' if recovered else '✗'}  \"{rec['text'][:50]}\"  → {pred}  ({lat:.0f}ms)")

    total_caught = caught_s1 + s2_recovered
    cascade_recall = 100 * total_caught / len(records)
    s2_recall = 100 * s2_recovered / len(slip_idx) if slip_idx else 0.0
    avg_lat = sum(lats) / len(lats) if lats else 0.0

    print(f"\n  [{source_name}] Stage-2 recovered {s2_recovered}/{len(slip_idx)} slip-throughs "
          f"({s2_recall:.1f}%)")
    print(f"  [{source_name}] Combined cascade recall: {cascade_recall:.1f}%  "
          f"(Stage-1: {100*caught_s1/len(records):.1f}%)")

    return {
        "n": len(records),
        "stage1_recall_%":    round(100 * caught_s1 / len(records), 1),
        "stage1_slip_throughs": len(slip_idx),
        "stage2_recovered":   s2_recovered,
        "stage2_recovery_%":  round(s2_recall, 1),
        "cascade_recall_%":   round(cascade_recall, 1),
        "avg_stage2_lat_ms":  round(avg_lat, 1),
        "slip_through_details": s2_details,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--stage2_model", default="qwen3:14b")
    parser.add_argument("--threshold", type=float, default=0.20)
    parser.add_argument("--data_dir", default=DATA_DIR)
    args = parser.parse_args()

    os.chdir(str(SCRIPT_DIR))

    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        available = [m["name"] for m in r.json().get("models", [])]
        print(f"Ollama models: {available}")
        if args.stage2_model not in available:
            candidates = [m for m in available if args.stage2_model.split(":")[0] in m]
            if candidates:
                args.stage2_model = candidates[0]
                print(f"Using: {args.stage2_model}")
            else:
                print(f"Model {args.stage2_model} not available. Run: ollama pull {args.stage2_model}")
                sys.exit(1)
    except Exception as e:
        print(f"Cannot reach Ollama: {e}\nStart with: ollama serve")
        sys.exit(1)

    model_path = args.model_path
    if model_path is None:
        for pat in ["rubert_stage1_seed42.pt", "cnn_bilstm_seed42.pt"]:
            c = list(Path(MODELS_DIR).glob(pat))
            if c:
                model_path = str(c[0])
                break
    print(f"\nStage-1 model : {model_path}")
    print(f"Stage-2 model : {args.stage2_model}")
    print(f"Threshold     : {args.threshold}")

    stage1, tokenizer = load_stage1(model_path)
    oos_groups = load_oos_combined(args.data_dir)

    all_results = {}
    for source, records in oos_groups.items():
        probs, preds = stage1_infer(stage1, tokenizer, records, args.threshold)
        result = run_cascade(records, probs, preds, args.stage2_model, source)
        all_results[source] = result

    print("\n" + "="*65)
    print(f"CASCADE OOS RECOVERY SUMMARY  [threshold={args.threshold}, Stage-2={args.stage2_model}]")
    print("="*65)
    print(f"{'Subtype':<14} {'Stage-1%':>9} {'Slips':>6} {'S2-Rec%':>8} {'Cascade%':>9}")
    print("-"*52)
    for src, r in all_results.items():
        print(f"{src:<14} {r['stage1_recall_%']:>9.1f} {r['stage1_slip_throughs']:>6} "
              f"{r['stage2_recovery_%']:>8.1f} {r['cascade_recall_%']:>9.1f}")

    out = Path(RESULTS_DIR) / "extra" / "cascade_oos_recovery.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "stage1_model":  model_path,
            "stage2_model":  args.stage2_model,
            "threshold":     args.threshold,
            "results":       all_results,
        }, f, indent=2, ensure_ascii=False)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
