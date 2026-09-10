"""
Train CNN-BiLSTM (Stage 1) and all baselines.
Usage:
    python train.py --model cnn_bilstm          # main model (5 seeds)
    python train.py --model mbert               # single baseline
    python train.py --all                        # everything
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, accuracy_score
from tqdm import tqdm

from config import STAGE1, BASELINES, NUM_CLASSES, MODELS_DIR, RESULTS_DIR, DATA_DIR
from dataset import get_datasets
from model import CNNBiLSTMClassifier, TransformerClassifier


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def calibrate_temperature(model, val_loader):
    model.eval()
    logits_list, labels_list = [], []
    with torch.no_grad():
        for batch in val_loader:
            ids = batch["input_ids"].to(DEVICE)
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
    model.temperature.data = torch.tensor([tau])
    return tau


def evaluate(model, loader, calibrate: bool = False):
    model.eval()
    preds, labels = [], []
    t0 = time.perf_counter()
    n_samples = 0
    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            lbls = batch["label"]
            if hasattr(model, "predict_proba") and calibrate:
                probs = model.predict_proba(ids, mask)
                p = probs.argmax(dim=-1).cpu()
            else:
                logits = model(ids, mask)
                p = logits.argmax(dim=-1).cpu()
            preds.extend(p.tolist())
            labels.extend(lbls.tolist())
            n_samples += len(lbls)
    elapsed = time.perf_counter() - t0
    latency_ms = elapsed / n_samples * 1000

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
        "accuracy":    round(acc,  2),
        "oos_f1":      round(oos_f1, 2),
        "latency_ms":  round(latency_ms, 1),
        "preds": preds,
        "labels": labels,
    }


def train_one_epoch(model, loader, optimizer, scheduler, criterion, phase_cfg):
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


def build_optimizer(model, phase_cfg, is_cnn_bilstm=False):
    if is_cnn_bilstm:
        bert_params = [p for p in model.bert.parameters() if p.requires_grad]
        head_params = (
            list(model.convs.parameters())
            + list(model.bilstm.parameters())
            + list(model.head.parameters())
        )
        groups = []
        if bert_params:
            groups.append({"params": bert_params, "lr": phase_cfg["lr_bert"]})
        groups.append({"params": head_params, "lr": phase_cfg["lr_head"]})
        return torch.optim.AdamW(groups, weight_decay=1e-2)
    else:
        return torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=1e-4,
        )


def train_cnn_bilstm(seed: int, data_dir: str = DATA_DIR, models_dir: str = MODELS_DIR):
    torch.manual_seed(seed)
    np.random.seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(STAGE1["bert_model"])
    train_ds, val_ds, test_ds = get_datasets(tokenizer, STAGE1["max_len"], data_dir)

    train_loader = DataLoader(train_ds, batch_size=STAGE1["batch_size"], shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=64,                   shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=64,                   shuffle=False, num_workers=0)

    model = CNNBiLSTMClassifier().to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = 0
    patience_count = 0
    best_state = None

    phases = STAGE1["phases"]
    for phase_idx, phase in enumerate(phases):
        if phase_idx == 0:
            model.freeze_bert()
        elif phase_idx == 1:
            model.unfreeze_bert_top_n(phase["unfreeze"])
        else:
            model.unfreeze_bert_all()

        optimizer = build_optimizer(model, phase, is_cnn_bilstm=True)
        total_steps = phase["epochs"] * len(train_loader)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
        )

        for epoch in range(phase["epochs"]):
            loss = train_one_epoch(model, train_loader, optimizer, scheduler, criterion, phase)
            val_res = evaluate(model, val_loader)
            val_f1 = val_res["f1_weighted"]
            print(f"  Phase{phase_idx+1} Ep{epoch+1:02d}  loss={loss:.4f}  val_F1={val_f1:.2f}")

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1
                if patience_count >= STAGE1["patience"]:
                    print(f"  Early stop at phase {phase_idx+1} epoch {epoch+1}")
                    break

    model.load_state_dict(best_state)
    model.to(DEVICE)
    tau = calibrate_temperature(model, val_loader)
    print(f"  Temperature τ = {tau:.4f}")

    test_res = evaluate(model, test_loader, calibrate=True)
    print(f"  TEST → F1w={test_res['f1_weighted']}  OOS-F1={test_res['oos_f1']}  lat={test_res['latency_ms']}ms")

    Path(models_dir).mkdir(parents=True, exist_ok=True)
    save_path = Path(models_dir) / f"cnn_bilstm_seed{seed}.pt"
    torch.save({"state_dict": best_state, "temperature": tau, "seed": seed}, save_path)
    return test_res


def train_rubert_stage1(seed: int, data_dir: str = DATA_DIR, models_dir: str = MODELS_DIR):
    """Train ruBERT + linear head with the same 3-phase protocol used for CNN-BiLSTM."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model_id = STAGE1["bert_model"]
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    train_ds, val_ds, test_ds = get_datasets(tokenizer, STAGE1["max_len"], data_dir)

    train_loader = DataLoader(train_ds, batch_size=STAGE1["batch_size"], shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=64,                   shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=64,                   shuffle=False, num_workers=0)

    model = TransformerClassifier(model_id).to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = 0
    patience_count = 0
    best_state = None

    phases = STAGE1["phases"]
    for phase_idx, phase in enumerate(phases):
        if phase_idx == 0:
            model.freeze_bert()
        elif phase_idx == 1:
            model.unfreeze_bert_top_n(phase["unfreeze"])
        else:
            model.unfreeze_bert_all()

        bert_params = [p for p in model.bert.parameters() if p.requires_grad]
        head_params = list(model.classifier.parameters())
        groups = []
        if bert_params:
            groups.append({"params": bert_params, "lr": phase["lr_bert"]})
        groups.append({"params": head_params, "lr": phase["lr_head"]})
        optimizer = torch.optim.AdamW(groups, weight_decay=1e-2)

        total_steps = phase["epochs"] * len(train_loader)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
        )

        for epoch in range(phase["epochs"]):
            loss = train_one_epoch(model, train_loader, optimizer, scheduler, criterion, phase)
            val_res = evaluate(model, val_loader)
            val_f1 = val_res["f1_weighted"]
            print(f"  Phase{phase_idx+1} Ep{epoch+1:02d}  loss={loss:.4f}  val_F1={val_f1:.2f}")

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1
                if patience_count >= STAGE1["patience"]:
                    print(f"  Early stop at phase {phase_idx+1} epoch {epoch+1}")
                    break

    model.load_state_dict(best_state)
    model.to(DEVICE)
    tau = calibrate_temperature(model, val_loader)
    print(f"  Temperature τ = {tau:.4f}")

    test_res = evaluate(model, test_loader, calibrate=True)
    print(f"  TEST → F1w={test_res['f1_weighted']}  OOS-F1={test_res['oos_f1']}  lat={test_res['latency_ms']}ms")

    Path(models_dir).mkdir(parents=True, exist_ok=True)
    save_path = Path(models_dir) / f"rubert_stage1_seed{seed}.pt"
    torch.save({"state_dict": best_state, "temperature": tau, "seed": seed}, save_path)
    return test_res


def train_baseline(name: str, model_id: str, data_dir: str = DATA_DIR, models_dir: str = MODELS_DIR):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    train_ds, val_ds, test_ds = get_datasets(tokenizer, 64, data_dir)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=64, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=64, shuffle=False, num_workers=0)

    model = TransformerClassifier(model_id).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-2)

    best_val_f1, best_state, patience = 0, None, 0

    for epoch in range(15):
        loss = train_one_epoch(model, train_loader, optimizer, None, criterion, {})
        val_res = evaluate(model, val_loader)
        print(f"  [{name}] Ep{epoch+1:02d}  loss={loss:.4f}  val_F1={val_res['f1_weighted']:.2f}")
        if val_res["f1_weighted"] > best_val_f1:
            best_val_f1 = val_res["f1_weighted"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 5:
                break

    model.load_state_dict(best_state)
    model.to(DEVICE)
    tau = calibrate_temperature(model, val_loader)
    print(f"  [{name}] Temperature τ = {tau:.4f}")
    test_res = evaluate(model, test_loader, calibrate=True)
    print(f"  [{name}] TEST → F1w={test_res['f1_weighted']}  lat={test_res['latency_ms']}ms")

    Path(models_dir).mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "name": name, "model_id": model_id, "temperature": tau},
               Path(models_dir) / f"{name}.pt")
    return test_res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="cnn_bilstm",
                        choices=["cnn_bilstm", "rubert_stage1", "mbert", "xlmr", "distilbert", "minilm", "rubert"])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--skip_trained", action="store_true",
                        help="Skip any model already present in training_results.json")
    parser.add_argument("--data_dir", default=DATA_DIR)
    parser.add_argument("--models_dir", default=MODELS_DIR)
    args = parser.parse_args()

    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)

    results_path = Path(RESULTS_DIR) / "training_results.json"
    existing_results = {}
    if results_path.exists():
        with open(results_path) as f:
            existing_results = json.load(f)

    def already_done(name):
        if not args.skip_trained:
            return False
        if name in existing_results:
            print(f"  [skip] {name} already in results — skipping.")
            return True
        return False

    all_results = dict(existing_results)

    if args.all or args.model == "cnn_bilstm":
        if not already_done("CNN-BiLSTM"):
            print("\n=== Training CNN-BiLSTM (5 seeds) ===")
            seed_results = []
            for seed in STAGE1["seeds"]:
                print(f"\n--- Seed {seed} ---")
                r = train_cnn_bilstm(seed, args.data_dir, args.models_dir)
                seed_results.append(r)
            f1s = [r["f1_weighted"] for r in seed_results]
            all_results["CNN-BiLSTM"] = {
                "f1_weighted": f"{np.mean(f1s):.2f} ± {np.std(f1s):.2f}",
                "f1_macro":    f"{np.mean([r['f1_macro'] for r in seed_results]):.2f}",
                "oos_f1":      f"{np.mean([r['oos_f1'] for r in seed_results]):.2f}",
                "latency_ms":  f"{np.mean([r['latency_ms'] for r in seed_results]):.1f}",
            }

    if args.all or args.model == "rubert_stage1":
        if not already_done("ruBERT-Stage1"):
            print("\n=== Training ruBERT + linear head, 3-phase protocol (5 seeds) ===")
            seed_results = []
            for seed in STAGE1["seeds"]:
                print(f"\n--- Seed {seed} ---")
                r = train_rubert_stage1(seed, args.data_dir, args.models_dir)
                seed_results.append(r)
            f1s = [r["f1_weighted"] for r in seed_results]
            all_results["ruBERT-Stage1"] = {
                "f1_weighted": f"{np.mean(f1s):.2f} ± {np.std(f1s):.2f}",
                "f1_macro":    f"{np.mean([r['f1_macro'] for r in seed_results]):.2f}",
                "oos_f1":      f"{np.mean([r['oos_f1'] for r in seed_results]):.2f}",
                "latency_ms":  f"{np.mean([r['latency_ms'] for r in seed_results]):.1f}",
            }

    baselines_to_run = list(BASELINES.items()) if args.all else []
    if not args.all and args.model in BASELINES:
        baselines_to_run = [(args.model, BASELINES[args.model])]

    for name, model_id in baselines_to_run:
        if already_done(name):
            continue
        print(f"\n=== Training baseline: {name} ({model_id}) ===")
        r = train_baseline(name, model_id, args.data_dir, args.models_dir)
        all_results[name] = {
            "f1_weighted": str(r["f1_weighted"]),
            "f1_macro":    str(r["f1_macro"]),
            "oos_f1":      str(r["oos_f1"]),
            "latency_ms":  str(r["latency_ms"]),
        }

    if all_results:
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults saved to {results_path}")
        print("\nTable VI preview:")
        print(f"{'Model':<25} {'F1w':>8} {'F1m':>8} {'OOS-F1':>8} {'Lat(ms)':>10}")
        print("-" * 62)
        for model_name, res in all_results.items():
            print(f"{model_name:<25} {res['f1_weighted']:>8} {res['f1_macro']:>8} "
                  f"{res['oos_f1']:>8} {res['latency_ms']:>10}")


if __name__ == "__main__":
    main()
