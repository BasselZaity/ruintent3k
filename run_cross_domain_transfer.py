"""
Cross-Domain Transfer Experiment.

Compares two fine-tuning conditions on RuBanking-400 (banking/e-commerce/support):

  A. TRANSFER  — start from the RuIntent-3k ruBERT checkpoint (saved_models/rubert.pt)
  B. SCRATCH   — start from the raw HuggingFace ruBERT weights

For each k ∈ K_SHOTS examples per class, trains both conditions (3 seeds each)
and reports weighted-F1 on the banking test set.

Usage (from experiments/):
    python run_cross_domain_transfer.py       # expects data/banking/ to already exist

Outputs:
    results/extra/cross_domain_transfer.json
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).parent))
from config import BASELINES, MODELS_DIR
from model import TransformerClassifier

DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR   = Path("results/extra")
BANKING_DIR   = Path("data/banking")
RUBERT_CKPT   = Path(MODELS_DIR) / "rubert.pt"
RUBERT_HF     = BASELINES["rubert"]   # DeepPavlov/rubert-base-cased

K_SHOTS       = [5, 10, 50, 100]   # examples per class
SEEDS         = [42, 7]
MAX_LEN       = 64
BATCH_SIZE    = 16
FINE_TUNE_LR  = 2e-5
EPOCHS        = 10
PATIENCE      = 3

BANKING_CLASSES = [
    "CheckBalance", "TransferMoney", "PayBill", "TrackOrder",
    "ReturnProduct", "ProductInquiry", "CustomerComplaint", "OpenAccount",
]
NUM_BANKING = len(BANKING_CLASSES)


# ── dataset ───────────────────────────────────────────────────────────────────
class BankingDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer):
        self.records   = records
        self.tokenizer = tokenizer
        self.label2id  = {c: i for i, c in enumerate(BANKING_CLASSES)}

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        enc = self.tokenizer(
            rec["text"],
            max_length=MAX_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(self.label2id[rec["label"]], dtype=torch.long),
        }


def load_split(split: str) -> list[dict]:
    fpath = BANKING_DIR / f"{split}.json"
    if not fpath.exists():
        sys.exit(f"Banking dataset not found: {fpath}")
    with open(fpath, encoding="utf-8") as f:
        return json.load(f)


def stratified_k_per_class(records: list[dict], k: int, seed: int) -> list[int]:
    """Return indices of k examples per class from records."""
    rng = np.random.default_rng(seed)
    label2idx: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        label2idx.setdefault(r["label"], []).append(i)
    indices = []
    for cls in BANKING_CLASSES:
        pool = label2idx.get(cls, [])
        chosen = rng.choice(pool, size=min(k, len(pool)), replace=False)
        indices.extend(chosen.tolist())
    return indices


# ── model init ────────────────────────────────────────────────────────────────
def load_transfer_model() -> TransformerClassifier:
    """Load RuIntent-3k checkpoint, replace head for 8-class banking task."""
    ckpt = torch.load(str(RUBERT_CKPT), map_location=DEVICE, weights_only=False)
    model_id = ckpt.get("model_id", RUBERT_HF)
    model = TransformerClassifier(model_id, num_classes=NUM_BANKING).to(DEVICE)
    # Load BERT backbone weights only (skip mismatched classifier head)
    state = {k: v for k, v in ckpt["state_dict"].items()
             if k.startswith("bert.")}
    model.load_state_dict(state, strict=False)
    return model


def load_scratch_model() -> TransformerClassifier:
    """Fresh TransformerClassifier from pre-trained ruBERT (no RuIntent-3k weights)."""
    return TransformerClassifier(RUBERT_HF, num_classes=NUM_BANKING).to(DEVICE)


# ── training ──────────────────────────────────────────────────────────────────
def fine_tune(model: TransformerClassifier,
              train_loader: DataLoader,
              val_loader:   DataLoader,
              seed: int) -> float:
    torch.manual_seed(seed)
    optimizer = AdamW(model.parameters(), lr=FINE_TUNE_LR, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, total_steps // 10),
        num_training_steps=total_steps,
    )
    criterion = torch.nn.CrossEntropyLoss()
    best_f1, best_state, patience_left = 0.0, None, PATIENCE

    for epoch in range(EPOCHS):
        model.train()
        for batch in train_loader:
            ids   = batch["input_ids"].to(DEVICE)
            mask  = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)
            optimizer.zero_grad()
            logits = model(ids, mask)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        # Validate
        model.eval()
        all_preds, all_gold = [], []
        with torch.no_grad():
            for batch in val_loader:
                ids  = batch["input_ids"].to(DEVICE)
                mask = batch["attention_mask"].to(DEVICE)
                logits = model(ids, mask)
                preds = logits.argmax(dim=-1).cpu().numpy()
                all_preds.extend(preds)
                all_gold.extend(batch["label"].numpy())
        val_f1 = f1_score(all_gold, all_preds, average="weighted", zero_division=0)

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_left = PATIENCE
        else:
            patience_left -= 1
            if patience_left == 0:
                break

    model.load_state_dict(best_state)
    return best_f1


@torch.no_grad()
def evaluate(model: TransformerClassifier, loader: DataLoader) -> float:
    model.eval()
    all_preds, all_gold = [], []
    for batch in loader:
        ids  = batch["input_ids"].to(DEVICE)
        mask = batch["attention_mask"].to(DEVICE)
        preds = model(ids, mask).argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_gold.extend(batch["label"].numpy())
    return f1_score(all_gold, all_preds, average="weighted", zero_division=0)


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Cross-Domain Transfer Experiment")
    print(f"  Source domain : RuIntent-3k  ({RUBERT_CKPT})")
    print(f"  Target domain : RuBanking-400 ({BANKING_DIR})")
    print(f"  K shots       : {K_SHOTS}")
    print(f"  Seeds         : {SEEDS}")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(RUBERT_HF)

    train_records = load_split("train")
    val_records   = load_split("val")
    test_records  = load_split("test")

    val_ds   = BankingDataset(val_records,  tokenizer)
    test_ds  = BankingDataset(test_records, tokenizer)
    val_loader  = DataLoader(val_ds,  batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    max_k = min(len(train_records) // NUM_BANKING, max(K_SHOTS))
    k_shots = [k for k in K_SHOTS if k <= max_k]
    print(f"\nEffective K_SHOTS (capped at {max_k}/class): {k_shots}")

    results = {"k_shots": k_shots, "seeds": SEEDS, "transfer": [], "scratch": []}

    for k in k_shots:
        print(f"\n── k={k} examples/class ───────────────────────────")
        transfer_f1s, scratch_f1s = [], []

        for seed in SEEDS:
            # Build k-shot training loader
            indices = stratified_k_per_class(train_records, k, seed)
            k_ds     = BankingDataset(train_records, tokenizer)
            k_subset = Subset(k_ds, indices)
            k_loader = DataLoader(k_subset, batch_size=min(BATCH_SIZE, k * NUM_BANKING),
                                  shuffle=True)

            # A — Transfer
            model_t = load_transfer_model()
            fine_tune(model_t, k_loader, val_loader, seed)
            f1_t = evaluate(model_t, test_loader) * 100
            transfer_f1s.append(f1_t)
            del model_t
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # B — Scratch
            model_s = load_scratch_model()
            fine_tune(model_s, k_loader, val_loader, seed)
            f1_s = evaluate(model_s, test_loader) * 100
            scratch_f1s.append(f1_s)
            del model_s
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            print(f"  seed={seed}: transfer={f1_t:.2f}%  scratch={f1_s:.2f}%")

        t_mean, t_std = float(np.mean(transfer_f1s)), float(np.std(transfer_f1s))
        s_mean, s_std = float(np.mean(scratch_f1s)),  float(np.std(scratch_f1s))
        print(f"  k={k}: transfer={t_mean:.2f}±{t_std:.2f}  "
              f"scratch={s_mean:.2f}±{s_std:.2f}  "
              f"gain={t_mean-s_mean:+.2f}pp")

        results["transfer"].append({"k": k, "mean": round(t_mean,2), "std": round(t_std,2), "runs": [round(x,2) for x in transfer_f1s]})
        results["scratch"].append( {"k": k, "mean": round(s_mean,2), "std": round(s_std,2), "runs": [round(x,2) for x in scratch_f1s]})

    out = RESULTS_DIR / "cross_domain_transfer.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved → {out}")

    # Summary table
    print("\n── Summary (weighted-F1 on RuBanking-400 test set) ──────────")
    print(f"{'k':>6}  {'Transfer F1':>14}  {'Scratch F1':>12}  {'Gain':>8}")
    print("-" * 52)
    for t, s in zip(results["transfer"], results["scratch"]):
        print(f"{t['k']:>6}  {t['mean']:>6.2f}±{t['std']:.2f}%  "
              f"{s['mean']:>6.2f}±{s['std']:.2f}%  "
              f"{t['mean']-s['mean']:>+7.2f}pp")


if __name__ == "__main__":
    main()
