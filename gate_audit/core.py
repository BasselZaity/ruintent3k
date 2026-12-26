from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

CLASSES = ["BookOrOrder", "SetReminder", "GetInformation", "SmartHomeControl", "Navigation",
           "PlayMedia", "CheckStatus", "Communication", "OOS"]
OOS = CLASSES.index("OOS")
SEEDS = [42, 7, 13, 21, 99]
TIERS = {"gen": "OOS", "reddit": "OOS_reddit", "adv": "OOS_adversarial"}
GATES = ["fixed_0.8", "conformal_0.05", "conformal_0.20"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def norm(text):
    return " ".join(text.casefold().split())


def softmax(z, t=1.0):
    z = z / t
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def paired(rows, values):
    if len(rows) != len(values):
        raise SystemExit(f"Length mismatch: {len(rows)} texts, {len(values)} logit rows.")
    return zip(rows, values)


def load_corrections(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {norm(r["text"]): CLASSES.index(r["new_label"]) for r in csv.DictReader(f)}


class Repo:
    def __init__(self, root, key="labse", corrections=None):
        self.root, self.key = Path(root), key
        self.corrections = load_corrections(corrections) if corrections else {}
        cache = self.root / "results" / "revision4" / "logits_cache.npz"
        if not cache.exists():
            raise SystemExit(f"{cache} not found. Point --repo at a full clone of ruintent3k.")
        with np.load(cache) as f:
            self.logits = {k: f[k] for k in f.files if k.startswith(key + "__")}
        self.rows = {s: read_json(self.root / "data" / f"{s}.json") for s in ("train", "val", "test")}
        self.tiers = {g: read_json(self.root / "data" / "test" / f"{n}.json") for g, n in TIERS.items()}
        texts = {s: {norm(r["text"]) for r in v} for s, v in self.rows.items()}
        self.conflicts = (texts["train"] & texts["val"]) | (texts["train"] & texts["test"]) | (texts["val"] & texts["test"])

    def items(self, seed):
        text, gold, group, z = [], [], [], []
        for r, v in paired(self.rows["test"], self.logits[f"{self.key}__{seed}__test"]):
            if r["label"] != "OOS":
                text.append(r["text"]); gold.append(CLASSES.index(r["label"])); group.append("inscope"); z.append(v)
        for g, rows in self.tiers.items():
            for r, v in paired(rows, self.logits[f"{self.key}__{seed}__{g}"]):
                text.append(r["text"]); gold.append(OOS); group.append(g); z.append(v)
        gold = [self.corrections.get(norm(t), y) for t, y in zip(text, gold)]
        keep = np.array([norm(t) not in self.conflicts for t in text])
        return {"idx": np.arange(len(text)), "text": np.array(text, object), "gold": np.array(gold),
                "group": np.array(group), "z": np.stack(z), "keep": keep}

    def val(self, seed):
        rows = self.rows["val"]
        keep = np.array([norm(r["text"]) not in self.conflicts for r in rows])
        y = np.array([CLASSES.index(r["label"]) for r in rows])
        return self.logits[f"{self.key}__{seed}__val"][keep], y[keep]

    def temperature(self, seed):
        return float(self.logits[f"{self.key}__{seed}__T"][0])


def load_labels(path):
    by_item, by_text = {}, {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        label = CLASSES.index(r["label"]) if r["label"] in CLASSES else -1
        if "seed" in r:
            by_item[(r["seed"], r["idx"])] = (r["text"], label)
        else:
            by_text[norm(r["text"])] = label
    return by_item, by_text


def align_labels(source, items, seed):
    by_item, by_text = source
    out = np.empty(len(items["idx"]), int)
    for i, text in enumerate(items["text"]):
        if by_item:
            saved, label = by_item[(seed, i)]
            if saved != text:
                raise SystemExit(f"Row mismatch at seed {seed}, item {i}: {saved!r} != {text!r}")
        else:
            label = by_text[norm(text)]
        out[i] = label
    return out


def escalate(gate, z, temp, zval, yval):
    kind, level = gate.split("_")
    if kind == "fixed":
        return softmax(z, temp).max(1) < float(level)
    scores = np.sort(1 - softmax(zval)[np.arange(len(yval)), yval])
    rank = min(int(np.ceil((len(scores) + 1) * (1 - float(level)))), len(scores))
    return (softmax(z).max(1) < 1 - scores[rank - 1]) | (z.argmax(1) == OOS)


def build_table(repo, seed, gate, strict, auditor, stage2):
    it = repo.items(seed)
    temp = repo.temperature(seed)
    zval, yval = repo.val(seed)
    pred = it["z"].argmax(1)
    conf = softmax(it["z"], temp).max(1)
    esc = escalate(gate, it["z"], temp, zval, yval)
    esc_strict = esc | escalate(strict, it["z"], temp, zval, yval)
    judge = align_labels(auditor, it, seed)
    second = align_labels(stage2, it, seed)
    vconf = softmax(zval, temp).max(1)[~escalate(gate, zval, temp, zval, yval)]
    cuts = np.quantile(vconf, [0.2, 0.5])
    t = {"group": it["group"], "gold": it["gold"], "conf": conf, "accept": ~esc, "accept_strict": ~esc_strict,
         "E": pred != it["gold"], "J": judge != pred, "pred_oos": pred == OOS,
         "final_ok": np.where(esc, second, pred) == it["gold"],
         "final_ok_strict": np.where(esc_strict, second, pred) == it["gold"],
         "final_oos": np.where(esc, second, pred) == OOS,
         "stratum": np.digitize(conf, cuts)}
    return {k: v[it["keep"]] for k, v in t.items()}


def split_half(table, rng):
    side = np.zeros(len(table["E"]), bool)
    for g in np.unique(table["group"]):
        idx = rng.permutation(np.flatnonzero(table["group"] == g))
        side[idx[: len(idx) // 2]] = True
    return {k: v[side] for k, v in table.items()}, {k: v[~side] for k, v in table.items()}


def shift_weights(table, scenario):
    g, ok = table["group"], ~table["E"]
    base = (g == "inscope").astype(float)
    if scenario == "none":
        w = base
    elif scenario in TIERS:
        w = (g == scenario).astype(float)
    elif scenario == "combined":
        w = sum((g == t) / max((g == t).sum(), 1) for t in TIERS)
    elif scenario == "benign_lowconf":
        good = (g == "inscope") & ok
        w = (good & (table["conf"] <= np.quantile(table["conf"][good], 0.25))).astype(float)
    elif scenario == "benign_oos":
        w = ((g != "inscope") & ok & table["accept"]).astype(float)
    elif scenario == "silent":
        w = (table["E"] & table["accept"] & (table["conf"] >= 0.9)).astype(float)
    else:
        raise ValueError(scenario)
    return base / base.sum(), w / w.sum() if w.sum() > 0 else None


def mixture(table, scenario, rho):
    base, extra = shift_weights(table, scenario)
    return None if extra is None else (1 - rho) * base + rho * extra


def accepted_risk(table, p, column="E"):
    a = p * table["accept"]
    return float((a * table[column]).sum() / a.sum())
