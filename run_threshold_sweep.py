"""
Threshold sweep for Table VIII — ruBERT + linear head Stage-1.

Prerequisites:
  pip install torch transformers scikit-learn requests tqdm

Stage-2 options (choose one):
  A) Ollama local  — pull the model once: ollama pull qwen3:14b
  B) Stage-1 only  — skip Stage-2 entirely (measures escalation rates only)

Usage examples:

  # Ollama / local Qwen3 (recommended — no API key needed)
  python run_threshold_sweep.py \
      --model_path ./rubert_linear_head \
      --test_data  ./data/ruintent3k_test.json \
      --tau        1.3 \
      --stage2     ollama \
      --ollama_model qwen3:14b

  # Stage-1 only (fastest — skips Stage-2 calls, reports escalation counts)
  python run_threshold_sweep.py \
      --model_path ./rubert_linear_head \
      --test_data  ./data/ruintent3k_test.json \
      --tau        1.3 \
      --stage2     none

  --model_path   : directory saved by trainer.save_model() or torch.save()
  --test_data    : JSON list of {"text": "...", "label": "BookOrOrder"|...|"OOS"}
  --tau          : temperature-scaling τ fitted on val set (default 1.0)
  --stage2       : "ollama" | "none"  (default: "ollama")
  --ollama_model : Ollama model tag   (default: "qwen3:14b")
  --ollama_url   : Ollama base URL    (default: http://localhost:11434)
"""

import argparse, json, os, time, statistics, requests
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, accuracy_score

INTENT_LABELS = [
    "BookOrOrder",
    "SetReminder",
    "GetInformation",
    "SmartHomeControl",
    "Navigation",
    "PlayMedia",
    "CheckStatus",
    "Communication",
    "OOS",
]
OOS_CLASS = "OOS"
THRESHOLDS = [0.50, 0.60, 0.70, 0.75, 0.80, 0.90]
LATENCY_REPEATS = 5

STAGE2_PROMPT = """Ты — классификатор намерений для голосового ассистента.

Фраза пользователя: «{utterance}»

Топ-3 кандидата от быстрого классификатора (по убыванию уверенности):
1. {c1} ({p1:.1%})
2. {c2} ({p2:.1%})
3. {c3} ({p3:.1%})

Доступные классы: GetInformation, BookOrOrder, SetReminder, PlayMedia,
SmartHomeControl, Navigation, Communication, CheckStatus, OOS.

Если ни один из кандидатов не подходит — назови наиболее подходящий класс из полного списка выше.
Ответь ОДНИМ словом — только именем класса, без пояснений."""


def load_model(model_path, device):
    model_path = os.path.abspath(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True)
    model.to(device).eval()
    return tokenizer, model


def stage1_inference(texts, tokenizer, model, tau, device, batch_size=32):
    all_probs, all_lat = [], []
    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        enc = tokenizer(
            batch, padding=True, truncation=True,
            max_length=64, return_tensors="pt"
        ).to(device)
        lats = []
        with torch.no_grad():
            for _ in range(LATENCY_REPEATS):
                t0 = time.perf_counter()
                out = model(**enc)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                lats.append((time.perf_counter() - t0) * 1000 / len(batch))
        probs = F.softmax(out.logits.float() / tau, dim=-1).cpu()
        all_probs.append(probs)
        all_lat.extend([statistics.median(lats)] * len(batch))
        if (i // batch_size) % 5 == 0:
            print(f"  Stage-1: {min(i + batch_size, len(texts))}/{len(texts)}", end="\r")
    print()
    return torch.cat(all_probs, dim=0), all_lat


def stage2_ollama(utterance, top3_idx, top3_probs, ollama_url, ollama_model):
    c1, c2, c3 = [INTENT_LABELS[i] for i in top3_idx]
    p1, p2, p3 = top3_probs
    prompt = STAGE2_PROMPT.format(
        utterance=utterance, c1=c1, p1=p1, c2=c2, p2=p2, c3=c3, p3=p3
    )
    payload = {
        "model": ollama_model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "num_predict": 20},
    }
    t0 = time.perf_counter()
    resp = requests.post(f"{ollama_url}/api/generate", json=payload, timeout=60)
    lat_ms = (time.perf_counter() - t0) * 1000
    raw = resp.json().get("response", "").strip().lower()
    for label in INTENT_LABELS:
        if label.lower() in raw or raw in label.lower():
            return label, lat_ms
    return OOS_CLASS, lat_ms


def compute_metrics(y_true, y_pred):
    f1w = f1_score(y_true, y_pred, average="weighted") * 100
    acc = accuracy_score(y_true, y_pred) * 100
    oos_true = [1 if y == OOS_CLASS else 0 for y in y_true]
    oos_pred = [1 if y == OOS_CLASS else 0 for y in y_pred]
    oos_f1 = f1_score(oos_true, oos_pred, average="binary", zero_division=0) * 100
    return f1w, acc, oos_f1


def run_sweep(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device  : {device}")
    print(f"Stage-2 : {args.stage2}" + (
        f" ({args.ollama_model} @ {args.ollama_url})" if args.stage2 == "ollama" else ""
    ))

    tokenizer, model = load_model(args.model_path, device)

    with open(args.test_data) as f:
        data = json.load(f)
    texts  = [d["text"]  for d in data]
    y_true = [d["label"] for d in data]
    print(f"Samples : {len(texts)}\n")

    print("Running Stage-1 inference...")
    probs, s1_lats = stage1_inference(texts, tokenizer, model, args.tau, device)

    header = "{:<6} {:>8} {:>9} {:>8} {:>14} {:>10}".format(
        "T", "F1₂", "F1_OOS", "Acc", "Stage-2 rate", "Lat (ms)"
    )
    print("\n" + header)
    print("-" * 62)

    results = []
    for T in THRESHOLDS:
        confidences  = probs.max(dim=1).values.tolist()
        s1_preds     = probs.argmax(dim=1).tolist()
        top3_indices = probs.topk(3, dim=1).indices.tolist()
        top3_values  = probs.topk(3, dim=1).values.tolist()

        y_pred, lats = [], []
        n_escalated  = 0

        for i, (conf, s1_pred, top3_idx, top3_prob, s1_lat) in enumerate(
            zip(confidences, s1_preds, top3_indices, top3_values, s1_lats)
        ):
            s1_label = INTENT_LABELS[s1_pred]
            if conf >= T:
                y_pred.append(s1_label)
                lats.append(s1_lat)
            else:
                n_escalated += 1
                if args.stage2 == "ollama":
                    s2_pred, s2_lat = stage2_ollama(
                        texts[i], top3_idx, top3_prob,
                        args.ollama_url, args.ollama_model
                    )
                    y_pred.append(s2_pred)
                    lats.append(s1_lat + s2_lat)
                else:
                    y_pred.append(s1_label)
                    lats.append(s1_lat)

        f1w, acc, oos_f1 = compute_metrics(y_true, y_pred)
        esc_rate = n_escalated / len(texts) * 100
        avg_lat  = statistics.median(lats)

        results.append(dict(T=T, f1w=round(f1w, 2), oos_f1=round(oos_f1, 2),
                            acc=round(acc, 2), esc_rate=round(esc_rate, 1),
                            lat=round(avg_lat, 1)))

        note = " ★" if T == 0.75 else ""
        if args.stage2 == "none" and n_escalated > 0:
            note += "  [Stage-2 skipped]"
        print("{:<6} {:>8.2f} {:>9.2f} {:>8.2f} {:>13.1f}% {:>9.1f}{}".format(
            T, f1w, oos_f1, acc, esc_rate, avg_lat, note
        ))

    out = "table_viii_updated.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out}")
    print("Share this file and the table in paper_revised_v10.docx will be updated automatically.")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_path",    required=True)
    p.add_argument("--test_data",     required=True)
    p.add_argument("--tau",           type=float, default=1.0)
    p.add_argument("--stage2",        default="ollama", choices=["ollama", "none"])
    p.add_argument("--ollama_model",  default="qwen3:14b")
    p.add_argument("--ollama_url",    default="http://localhost:11434")
    args = p.parse_args()
    run_sweep(args)