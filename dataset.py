import json
import os
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from config import DATA_DIR, INTENT_CLASSES


class IntentDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_len: int = 64):
        self.records = records
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.label2id = {c: i for i, c in enumerate(INTENT_CLASSES)}

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        enc = self.tokenizer(
            rec["text"],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(self.label2id[rec["label"]], dtype=torch.long),
        }


OOS_SOURCES = ("generated", "reddit", "adversarial")


def load_split(split: str, data_dir: str = DATA_DIR) -> list[dict]:
    fpath = Path(data_dir) / f"{split}.json"
    if not fpath.exists():
        raise FileNotFoundError(f"Dataset not found: {fpath}")
    with open(fpath, encoding="utf-8") as f:
        return json.load(f)


def load_oos_by_source(source: str, data_dir: str = DATA_DIR) -> list[dict]:
    """Return OOS test records filtered by source: 'generated', 'reddit', or 'adversarial'."""
    if source not in OOS_SOURCES:
        raise ValueError(f"Unknown OOS source '{source}'. Choose from {OOS_SOURCES}")
    fpath = Path(data_dir) / "test" / "OOS_combined.json"
    if not fpath.exists():
        raise FileNotFoundError(f"Combined OOS file not found: {fpath}")
    with open(fpath, encoding="utf-8") as f:
        records = json.load(f)
    return [r for r in records if r.get("source") == source]


def load_oos_combined(data_dir: str = DATA_DIR) -> dict[str, list[dict]]:
    """Return all OOS test records grouped by source."""
    return {src: load_oos_by_source(src, data_dir) for src in OOS_SOURCES}


def get_datasets(tokenizer, max_len: int = 64, data_dir: str = DATA_DIR):
    train_records = load_split("train", data_dir)
    val_records   = load_split("val",   data_dir)
    test_records  = load_split("test",  data_dir)
    return (
        IntentDataset(train_records, tokenizer, max_len),
        IntentDataset(val_records,   tokenizer, max_len),
        IntentDataset(test_records,  tokenizer, max_len),
    )
