"""
External Validation on MASSIVE Russian Subset.

Downloads the MASSIVE dataset (AmazonScience/massive, ru-RU config),
maps its 60 intents to the 9 RuIntent-3k classes, and evaluates the
saved ruBERT model zero-shot (no fine-tuning on MASSIVE).

Outputs:
  results/extra/massive_validation.json

Usage:
  cd experiments/
  python run_massive_validation.py

Requirements (beyond project requirements.txt):
  pip install datasets
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    f1_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from config import BASELINES, INTENT_CLASSES, IN_SCOPE_CLASSES, MODELS_DIR
from model import TransformerClassifier

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = Path(__file__).parent / "results" / "extra"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RUBERT_CHECKPOINT = Path(MODELS_DIR) / "rubert.pt"  # overridden by --model_path
RUBERT_MODEL_ID   = BASELINES["rubert"]   # DeepPavlov/rubert-base-cased

THRESHOLDS = [0.5, 0.6, 0.7, 0.75, 0.8, 0.9]
RECOMMENDED_TAU = 0.8
MAX_LEN = 64
BATCH_SIZE = 64

# ── intent mapping ────────────────────────────────────────────────────────────
# Maps each of MASSIVE's 60 intents to the nearest RuIntent-3k class.
# Intents with no natural match are marked None (used as external OOS probes).
MASSIVE_TO_RUINTENT = {
    # SetReminder
    "alarm_set":           "SetReminder",
    "alarm_remove":        "SetReminder",
    "calendar_set":        "SetReminder",
    "calendar_remove":     "SetReminder",
    "lists_createoradd":   "SetReminder",
    "lists_remove":        "SetReminder",
    # CheckStatus
    "alarm_query":         "CheckStatus",
    "calendar_query":      "CheckStatus",
    "lists_query":         "CheckStatus",
    "music_query":         "CheckStatus",
    "email_query":         "CheckStatus",
    "qa_stock":            "CheckStatus",
    "takeaway_query":      "CheckStatus",
    "transport_query":     "CheckStatus",
    # GetInformation
    "cooking_recipe":      "GetInformation",
    "datetime_query":      "GetInformation",
    "datetime_convert":    "GetInformation",
    "general_quirky":      "GetInformation",
    "general_joke":        "GetInformation",
    "news_query":          "GetInformation",
    "qa_currency":         "GetInformation",
    "qa_definition":       "GetInformation",
    "qa_factoid":          "GetInformation",
    "qa_maths":            "GetInformation",
    "social_query":        "GetInformation",
    "weather_query":       "GetInformation",
    "recommendation_events":  "GetInformation",
    "recommendation_movies":  "GetInformation",
    # SmartHomeControl
    "iot_cleaning":        "SmartHomeControl",
    "iot_coffee":          "SmartHomeControl",
    "iot_hue_lightchange": "SmartHomeControl",
    "iot_hue_lightdim":    "SmartHomeControl",
    "iot_hue_lightoff":    "SmartHomeControl",
    "iot_hue_lighton":     "SmartHomeControl",
    "iot_hue_lightup":     "SmartHomeControl",
    "iot_wemo_off":        "SmartHomeControl",
    "iot_wemo_on":         "SmartHomeControl",
    "audio_volume_down":   "SmartHomeControl",
    "audio_volume_mute":   "SmartHomeControl",
    "audio_volume_up":     "SmartHomeControl",
    "audio_volume_other":  "SmartHomeControl",
    # Navigation
    "recommendation_locations": "Navigation",
    "transport_traffic":   "Navigation",
    # PlayMedia
    "music_dislikeness":   "PlayMedia",
    "music_likeness":      "PlayMedia",
    "music_settings":      "PlayMedia",
    "play_audiobook":      "PlayMedia",
    "play_game":           "PlayMedia",
    "play_music":          "PlayMedia",
    "play_podcasts":       "PlayMedia",
    "play_radio":          "PlayMedia",
    # BookOrOrder
    "takeaway_order":      "BookOrOrder",
    "transport_taxi":      "BookOrOrder",
    "transport_ticket":    "BookOrOrder",
    # Communication
    "email_addcontact":    "Communication",
    "email_querycontact":  "Communication",
    "email_sendemail":     "Communication",
    "social_post":         "Communication",
    # External OOS — no natural mapping to RuIntent-3k domain
    "screen_addapp":       None,
    "spelling_query":      None,
}


# ── model loading ─────────────────────────────────────────────────────────────
def load_rubert(ckpt_path: Path) -> tuple[TransformerClassifier, AutoTokenizer]:
    print(f"Loading ruBERT checkpoint: {ckpt_path}")
    ckpt = torch.load(str(ckpt_path), map_location=DEVICE, weights_only=False)
    model_id = ckpt.get("model_id", RUBERT_MODEL_ID)
    model = TransformerClassifier(model_id).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    return model, tokenizer


# ── dataset ───────────────────────────────────────────────────────────────────
class MASSIVEDataset(Dataset):
    def __init__(self, texts: list[str], tokenizer, max_len: int = MAX_LEN):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }


# ── MASSIVE loader ────────────────────────────────────────────────────────────
def _save_local_cache(records: list[dict]) -> None:
    """Write downloaded records to data/ru-RU.jsonl so subsequent runs skip the API."""
    import json as _json
    cache_dir = Path(__file__).parent / "data"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "ru-RU.jsonl"
    with open(cache_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(_json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  Cached to {cache_path} — subsequent runs will use local file.")


def _load_massive_ru() -> list[dict]:
    """
    Load MASSIVE ru-RU test split, bypassing the broken loading script.
    Strategy:
      1. Use huggingface_hub to list repo files and download the ru-RU parquet.
      2. Fall back to the HuggingFace datasets-server API (JSON rows).
    """
    import tempfile, json as _json
    import urllib.request as _req
    import pandas as pd

    # ── Strategy 0: local file (manual download fallback) ──────────────
    local_candidates = [
        Path(__file__).parent / "data" / "ru-RU.jsonl",
        Path(__file__).parent / "ru-RU.jsonl",
    ]
    for local in local_candidates:
        if local.exists() and local.stat().st_size > 10_000:  # skip truncated/bad downloads
            print(f"  Using local file: {local}")
            records = []
            try:
                with open(local, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        obj = _json.loads(line)
                        split = obj.get("split")
                        if split is None or split == "test":
                            intent = obj.get("intent_str") or obj.get("intent", "")
                            records.append({"utt": obj["utt"], "intent_str": intent})
            except Exception as e:
                print(f"  Local file parse error: {e} — skipping.")
                records = []
            if records:
                return records

    # ── Strategy 1: huggingface_hub file download ──────────────────────
    try:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi()
        all_files = list(api.list_repo_files("AmazonScience/massive", repo_type="dataset"))
        # Find test parquet files for ru-RU
        ru_test = [f for f in all_files
                   if "ru-RU" in f and "test" in f and f.endswith(".parquet")]
        if not ru_test:
            # Some versions store as ru_RU or similar
            ru_test = [f for f in all_files
                       if ("ru" in f.lower()) and "test" in f and f.endswith(".parquet")]
        if ru_test:
            print(f"  Found parquet files: {ru_test}")
            frames = []
            for fname in ru_test:
                local = hf_hub_download("AmazonScience/massive", fname, repo_type="dataset")
                frames.append(pd.read_parquet(local, columns=["utt", "intent_str"]))
            df = pd.concat(frames, ignore_index=True)
            records = df.to_dict(orient="records")
            _save_local_cache(records)
            return records
    except Exception as e:
        print(f"  huggingface_hub strategy failed: {e}")

    # ── Strategy 2: MASSIVE GitHub JSONL (official source) ─────────────
    # The MASSIVE authors host the raw JSONL on GitHub under alexa/massive.
    # All splits are in one file per locale; filter by split == "test".
    GITHUB_URLS = [
        "https://raw.githubusercontent.com/alexa/massive/main/data/1.0/ru-RU.jsonl",
        "https://raw.githubusercontent.com/alexa/massive/main/data/ru-RU.jsonl",
        "https://github.com/alexa/massive/raw/main/data/1.0/ru-RU.jsonl",
    ]
    for url in GITHUB_URLS:
        try:
            print(f"  Trying GitHub: {url}")
            r = _req.urlopen(url, timeout=60)
            records = []
            for line in r.read().decode("utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = _json.loads(line)
                if obj.get("split") == "test":
                    # field may be "intent_str" or "intent" (string label)
                    intent = obj.get("intent_str") or obj.get("intent", "")
                    records.append({"utt": obj["utt"], "intent_str": intent})
            if records:
                print(f"  Downloaded {len(records)} test records.")
                return records
        except Exception as e:
            print(f"  GitHub strategy failed: {e}")

    # ── Strategy 3: datasets-server API ──────────────────────────────
    # MASSIVE returns intent as an integer; map it back to string via
    # the 60-label list in the ClassLabel order of the dataset.
    MASSIVE_ID2STR = [
        "datetime_query", "iot_hue_lightchange", "transport_ticket", "takeaway_query",
        "qa_stock", "general_greet", "recommendation_events", "music_dislikeness",
        "iot_wemo_off", "cooking_recipe", "qa_currency", "transport_traffic",
        "general_quirky", "weather_query", "audio_volume_up", "email_addcontact",
        "takeaway_order", "email_querycontact", "iot_hue_lightup", "recommendation_locations",
        "play_audiobook", "lists_createoradd", "news_query", "alarm_query",
        "iot_wemo_on", "general_joke", "qa_definition", "social_query",
        "music_settings", "audio_volume_other", "calendar_remove", "iot_hue_lightdim",
        "calendar_query", "email_sendemail", "iot_cleaning", "audio_volume_down",
        "play_radio", "cooking_query", "datetime_convert", "qa_maths",
        "iot_hue_lightoff", "iot_hue_lighton", "transport_query", "music_likeness",
        "email_query", "play_music", "audio_volume_mute", "social_post",
        "alarm_set", "qa_factoid", "calendar_set", "play_game",
        "alarm_remove", "lists_remove", "transport_taxi", "recommendation_movies",
        "iot_coffee", "music_query", "play_podcasts", "lists_query",
    ]
    try:
        print("  Trying HF datasets-server API …")
        base = ("https://datasets-server.huggingface.co/rows"
                "?dataset=AmazonScience%2Fmassive&config=ru-RU&split=test")
        records, offset, page = [], 0, 100
        while True:
            url = f"{base}&offset={offset}&length={page}"
            r = _req.urlopen(url, timeout=30)
            data = _json.loads(r.read())
            rows = data.get("rows", [])
            for item in rows:
                row = item.get("row", {})
                # Prefer string field; fall back to integer → label lookup
                intent = (row.get("intent_str")
                          or MASSIVE_ID2STR[int(row["intent"])])
                records.append({"utt": row["utt"], "intent_str": intent})
            if len(rows) < page:
                break
            offset += page
        if records:
            print(f"  Downloaded {len(records)} records via datasets-server.")
            _save_local_cache(records)
            return records
    except Exception as e:
        print(f"  datasets-server strategy failed: {e}")

    # ── Nothing worked ──────────────────────────────────────────────────
    print("\nCould not download MASSIVE automatically. Run from experiments/:")
    print("  mkdir -p data")
    print("  curl -L 'https://raw.githubusercontent.com/alexa/massive/main/data/1.0/ru-RU.jsonl' \\")
    print("       -o data/ru-RU.jsonl")
    print("Then re-run — the script will detect the local file automatically.")
    sys.exit(1)


# ── inference ─────────────────────────────────────────────────────────────────
@torch.no_grad()
def run_inference(model, loader) -> tuple[np.ndarray, np.ndarray, float]:
    """Returns (probs [N×C], preds [N], avg_latency_ms)."""
    all_probs, latencies = [], []
    for batch in loader:
        ids  = batch["input_ids"].to(DEVICE)
        mask = batch["attention_mask"].to(DEVICE)
        t0 = time.perf_counter()
        probs = model.predict_proba(ids, mask).cpu().numpy()
        latencies.append((time.perf_counter() - t0) * 1000 / len(ids))
        all_probs.append(probs)
    all_probs = np.concatenate(all_probs)
    preds = all_probs.argmax(axis=1)
    return all_probs, preds, float(np.mean(latencies))


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default=None,
                        help="Path to .pt checkpoint (overrides RUBERT_CHECKPOINT)")
    parser.add_argument("--output", default=None,
                        help="Output JSON path (default: results/extra/massive_validation.json)")
    args = parser.parse_args()

    global RUBERT_CHECKPOINT
    if args.model_path:
        RUBERT_CHECKPOINT = Path(args.model_path)
        print(f"Using checkpoint: {RUBERT_CHECKPOINT}")

    print("=" * 60)
    print("External Validation — MASSIVE Russian")
    print("=" * 60)

    # 1. Load MASSIVE Russian test split
    print("\nDownloading MASSIVE ru-RU test split …")
    samples = _load_massive_ru()
    print(f"  Loaded {len(samples)} samples, "
          f"{len(set(s['intent_str'] for s in samples))} intents.")

    # 2. Apply mapping
    label2id = {c: i for i, c in enumerate(INTENT_CLASSES)}
    id2label = {i: c for c, i in label2id.items()}

    texts_inscope, gold_inscope, texts_oos = [], [], []
    skipped = 0
    for row in samples:
        intent = row["intent_str"]
        mapped = MASSIVE_TO_RUINTENT.get(intent, "UNKNOWN")
        if mapped is None:
            texts_oos.append(row["utt"])
        elif mapped == "UNKNOWN":
            skipped += 1
        else:
            texts_inscope.append(row["utt"])
            gold_inscope.append(label2id[mapped])

    print(f"\n  In-scope samples : {len(texts_inscope)}")
    print(f"  External OOS     : {len(texts_oos)}")
    print(f"  Unmapped (skip)  : {skipped}")

    # 3. Load model
    if not RUBERT_CHECKPOINT.exists():
        sys.exit(f"Checkpoint not found: {RUBERT_CHECKPOINT}")
    model, tokenizer = load_rubert(RUBERT_CHECKPOINT)

    # 4. Inference — in-scope
    print("\nRunning inference on in-scope MASSIVE samples …")
    ds_is = MASSIVEDataset(texts_inscope, tokenizer)
    loader_is = DataLoader(ds_is, batch_size=BATCH_SIZE, shuffle=False)
    probs_is, preds_is, lat_is = run_inference(model, loader_is)
    max_conf_is = probs_is.max(axis=1)

    # 5. Inference — external OOS
    print("Running inference on external OOS samples …")
    ds_oos = MASSIVEDataset(texts_oos, tokenizer)
    loader_oos = DataLoader(ds_oos, batch_size=BATCH_SIZE, shuffle=False)
    probs_oos, _, lat_oos = run_inference(model, loader_oos)
    max_conf_oos = probs_oos.max(axis=1)

    # 6. In-scope accuracy
    gold_arr = np.array(gold_inscope)
    correct = (preds_is == gold_arr)
    acc = correct.mean()
    f1w = f1_score(gold_arr, preds_is, average="weighted", zero_division=0)
    f1m = f1_score(gold_arr, preds_is, average="macro",    zero_division=0)

    print(f"\n  Zero-shot in-scope accuracy : {acc*100:.2f}%")
    print(f"  Weighted F1                 : {f1w*100:.2f}%")
    print(f"  Macro F1                    : {f1m*100:.2f}%")

    # 7. OOS detection via threshold (OOS class = index 8)
    oos_id = label2id["OOS"]
    oos_scores_is  = probs_is[:, oos_id]
    oos_scores_oos = probs_oos[:, oos_id]
    all_oos_scores = np.concatenate([oos_scores_is, oos_scores_oos])
    all_oos_labels = np.concatenate([np.zeros(len(oos_scores_is)),
                                     np.ones(len(oos_scores_oos))])

    auroc = roc_auc_score(all_oos_labels, all_oos_scores) if len(texts_oos) > 0 else None

    # 8. Threshold sweep (escalation = max_conf < τ)
    threshold_results = []
    for tau in THRESHOLDS:
        esc_is  = (max_conf_is  < tau).mean()   # in-scope escalated (false alarm)
        esc_oos = (max_conf_oos < tau).mean()   # OOS escalated (correct)
        threshold_results.append({
            "threshold":        tau,
            "inscope_esc_rate": round(float(esc_is  * 100), 2),
            "oos_esc_rate":     round(float(esc_oos * 100), 2),
        })
        star = " ★" if tau == RECOMMENDED_TAU else ""
        print(f"  τ={tau:.2f}  in-scope escalated={esc_is*100:.1f}%  "
              f"OOS escalated={esc_oos*100:.1f}%{star}")

    # recommended operating point
    rec = next(r for r in threshold_results if r["threshold"] == RECOMMENDED_TAU)

    # 9. Per-class breakdown (in-scope only)
    unique_golds = sorted(set(gold_inscope))
    per_class = {}
    for cid in unique_golds:
        mask = gold_arr == cid
        if mask.sum() == 0:
            continue
        per_class[id2label[cid]] = {
            "n":        int(mask.sum()),
            "accuracy": round(float(correct[mask].mean() * 100), 2),
            "avg_conf": round(float(max_conf_is[mask].mean() * 100), 2),
        }

    # 10. Save results
    results = {
        "dataset":         "AmazonScience/massive (ru-RU, test split)",
        "model":           str(RUBERT_CHECKPOINT),
        "n_inscope":       len(texts_inscope),
        "n_external_oos":  len(texts_oos),
        "zero_shot": {
            "accuracy":       round(float(acc  * 100), 2),
            "f1_weighted":    round(float(f1w  * 100), 2),
            "f1_macro":       round(float(f1m  * 100), 2),
            "latency_ms":     round(lat_is, 2),
        },
        "oos_detection": {
            "auroc":                  round(float(auroc), 4) if auroc else None,
            "recommended_tau":        RECOMMENDED_TAU,
            "oos_escalation_at_tau":  rec["oos_esc_rate"],
            "inscope_esc_at_tau":     rec["inscope_esc_rate"],
        },
        "threshold_sweep":  threshold_results,
        "per_class":        per_class,
        "intent_mapping":   {k: v for k, v in MASSIVE_TO_RUINTENT.items()},
    }

    out = Path(args.output) if args.output else RESULTS_DIR / "massive_validation.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved → {out}")

    print("\n── Summary ──────────────────────────────────────────────")
    print(f"  Zero-shot weighted F1 on MASSIVE-ru : {f1w*100:.2f}%")
    print(f"  External OOS escalation @ τ=0.8    : {rec['oos_esc_rate']}%")
    print(f"  In-scope false-alarm rate @ τ=0.8  : {rec['inscope_esc_rate']}%")
    if auroc:
        print(f"  OOS AUROC (external)               : {auroc:.4f}")


if __name__ == "__main__":
    main()
