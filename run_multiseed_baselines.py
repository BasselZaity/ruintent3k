"""
Multi-seed training for all baseline transformer models.
Produces mean ± std F1 for Table 4, matching CNN-BiLSTM and ruBERT-Stage1 reporting.

Usage:
    python run_multiseed_baselines.py                    # all 6 baselines, 5 seeds
    python run_multiseed_baselines.py --model rubert     # single model
    python run_multiseed_baselines.py --seeds 42 7 13   # custom seeds
    python run_multiseed_baselines.py --skip_trained     # resume interrupted run

Device priority: CUDA → MPS (Apple Silicon) → CPU
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, accuracy_score
from tqdm import tqdm

from config import BASELINES, NUM_CLASSES, MODELS_DIR, RESULTS_DIR, DATA_DIR
from dataset import get_datasets
from model import TransformerClassifier


def get_device():
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
        name = "Apple MPS"
    else:
        dev = torch.device("cpu")
        name = "CPU"
    print(f"Device: {name} ({dev})")
    return dev


DEVICE = get_device()


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def calibrate_temperature(model, val_loader):
    model.eval()
    logits_list, labels_list = [], []
    with torch.no_grad():
        for batch in val_loader:
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            logits = model(ids, mask, calibrate=False)
            logits_list.append(logits.cpu())
            labels_list.append(batch["label"])
    logits_all = torch.cat(logits_list)
    labels_all = torch.cat(labels_list)

    nll = nn.CrossEntropyLoss()
    T = nn.Parameter(torch.ones(1))
    opt = torch.optim.LBFGS([T], lr=0.01, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = nll(logits_all / T.clamp(min=1e-3), labels_all)
        loss.backward()
        return loss

    opt.step(closure)
    tau = T.item()
    model.temperature.data = torch.tensor([tau]).to(DEVICE)
    return tau


def evaluate(model, loader):
    model.eval()
    preds, labels = [], []
    t0 = time.perf_counter()
    n_samples = 0
    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            probs = model.predict_proba(ids, mask)
            p = probs.argmax(dim=-1).cpu()
            preds.extend(p.tolist())
            labels.extend(batch["label"].tolist())
            n_samples += len(batch["label"])
    latency_ms = (time.perf_counter() - t0) / n_samples * 1000
    f1_w  = f1_score(labels, preds, average="weighted", zero_division=0) * 100
    f1_m  = f1_score(labels, preds, average="macro",    zero_division=0) * 100
    acc   = accuracy_score(labels, preds) * 100
    oos_f1 = f1_score(
        [1 if l == NUM_CLASSES - 1 else 0 for l in labels],
        [1 if p == NUM_CLASSES - 1 else 0 for p in preds],
        zero_division=0,
    ) * 100
    return {
        "f1_weighted": round(f1_w, 2),
        "f1_macro":    round(f1_m, 2),
        "accuracy":    round(acc, 2),
        "oos_f1":      round(oos_f1, 2),
        "latency_ms":  round(latency_ms, 2),
    }


def train_one_epoch(model, loader, optimizer, scheduler, criterion):
    model.train()
    total_loss = 0
    for batch in loader:
        optimizer.zero_grad()
        ids  = batch["input_ids"].to(DEVICE)
        mask = batch["attention_mask"].to(DEVICE)
        lbls = batch["label"].to(DEVICE)
        logits = model(ids, mask)
        loss = criterion(logits, lbls)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler:
            scheduler.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def train_baseline_seeded(name: str, model_id: str, seed: int,
                          data_dir: str = DATA_DIR, models_dir: str = MODELS_DIR):
    set_seed(seed)
    print(f"\n  [{name}] seed={seed}")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    train_ds, val_ds, test_ds = get_datasets(tokenizer, 64, data_dir)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=64, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=64, shuffle=False, num_workers=0)

    model = TransformerClassifier(model_id).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-2)

    total_steps = 15 * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=total_steps // 10,
        num_training_steps=total_steps,
    )

    best_val_f1, best_state, patience = 0.0, None, 0

    for epoch in range(15):
        loss = train_one_epoch(model, train_loader, optimizer, scheduler, criterion)
        val_res = evaluate(model, val_loader)
        val_f1 = val_res["f1_weighted"]
        print(f"    Ep{epoch+1:02d}  loss={loss:.4f}  val_F1={val_f1:.2f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 5:
                print(f"    Early stop at epoch {epoch+1}")
                break

    model.load_state_dict(best_state)
    model.to(DEVICE)
    tau = calibrate_temperature(model, val_loader)
    print(f"    Temperature T={tau:.4f}")

    test_res = evaluate(model, test_loader)
    print(f"    TEST → F1w={test_res['f1_weighted']}  OOS-F1={test_res['oos_f1']}  lat={test_res['latency_ms']}ms")

    Path(models_dir).mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": best_state, "name": name, "model_id": model_id,
         "temperature": tau, "seed": seed},
        Path(models_dir) / f"{name}_seed{seed}.pt",
    )
    return test_res


def aggregate(seed_results: list[dict]) -> dict:
    f1s  = [r["f1_weighted"] for r in seed_results]
    oos  = [r["oos_f1"]      for r in seed_results]
    lats = [r["latency_ms"]  for r in seed_results]
    return {
        "f1_weighted":    f"{np.mean(f1s):.2f} ± {np.std(f1s):.2f}",
        "f1_macro":       f"{np.mean([r['f1_macro'] for r in seed_results]):.2f}",
        "oos_f1":         f"{np.mean(oos):.2f} ± {np.std(oos):.2f}",
        "latency_ms":     f"{np.mean(lats):.1f}",
        "seeds":          [r["f1_weighted"] for r in seed_results],
        "n_seeds":        len(seed_results),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, choices=list(BASELINES.keys()),
                        help="Train a single model only")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 13, 21, 99])
    parser.add_argument("--skip_trained", action="store_true",
                        help="Skip models already in multiseed_results.json")
    parser.add_argument("--data_dir",   default=DATA_DIR)
    parser.add_argument("--models_dir", default=MODELS_DIR)
    args = parser.parse_args()

    results_path = Path(RESULTS_DIR) / "multiseed_results.json"
    existing = {}
    if results_path.exists():
        with open(results_path) as f:
            existing = json.load(f)

    models_to_run = {args.model: BASELINES[args.model]} if args.model else BASELINES

    all_results = dict(existing)

    for name, model_id in models_to_run.items():
        if args.skip_trained and name in existing:
            print(f"[skip] {name} already in multiseed_results.json")
            continue

        print(f"\n{'='*60}")
        print(f"Model: {name}  ({model_id})")
        print(f"Seeds: {args.seeds}")
        print(f"{'='*60}")

        t_start = time.time()
        seed_results = []
        for seed in args.seeds:
            r = train_baseline_seeded(name, model_id, seed, args.data_dir, args.models_dir)
            seed_results.append(r)

        elapsed = time.time() - t_start
        agg = aggregate(seed_results)
        agg["total_time_min"] = round(elapsed / 60, 1)
        all_results[name] = agg

        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\n  {name}: {agg['f1_weighted']} ({elapsed/60:.1f} min)")

    print(f"\n\n{'='*60}")
    print("FINAL RESULTS (multi-seed)")
    print(f"{'='*60}")
    print(f"{'Model':<20} {'F1w (mean±std)':>20} {'OOS-F1':>20} {'Lat(ms)':>10} {'Seeds':>7}")
    print("-" * 80)
    for name, res in all_results.items():
        f1_str  = res.get("f1_weighted", "—")
        oos_str = res.get("oos_f1",      "—")
        lat_str = res.get("latency_ms",  "—")
        n       = res.get("n_seeds",     "?")
        print(f"{name:<20} {f1_str:>20} {oos_str:>20} {lat_str:>10} {n:>7}")

    print(f"\nSaved to: {results_path}")


if __name__ == "__main__":
    main()
