from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

import core

SYSTEM = """Ты — независимый аудитор системы распознавания намерений для русскоязычного голосового ассистента.
Определи намерение фразы. Доступные классы:
- BookOrOrder: бронирование, заказ такси, столика, билетов, доставки
- SetReminder: напоминание, будильник, таймер
- GetInformation: запрос погоды, новостей, фактов, курса валют
- SmartHomeControl: управление умным домом (свет, температура, шторы)
- Navigation: маршруты, адреса, пробки, расстояния
- PlayMedia: музыка, подкасты, видео, радио
- CheckStatus: статус заказа, рейса, баланса, посылки
- Communication: звонки, сообщения, письма
- OOS: запрос не относится ни к одному классу выше
Ответь одним английским названием класса, без пояснений."""


def parse(raw):
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    hits = {c for c in core.CLASSES if re.search(rf"\b{c}\b", text, re.IGNORECASE)}
    return hits.pop() if len(hits) == 1 else "INVALID"


def ask(args, text):
    body = {"model": args.model, "temperature": 0.0, "max_tokens": args.max_tokens,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Фраза: «{text}»"}]}
    if args.no_think:
        if "deepseek.com" in args.url:
            body["thinking"] = {"type": "disabled"}
        else:
            body["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {"Authorization": f"Bearer {os.environ.get('AUDITOR_API_KEY', 'none')}"}
    for attempt in range(4):
        try:
            start = time.perf_counter()
            r = requests.post(args.url.rstrip("/") + "/chat/completions", json=body, headers=headers, timeout=300)
            r.raise_for_status()
            data = r.json()
            raw = data["choices"][0]["message"]["content"] or ""
            return {"text": text, "raw": raw, "label": parse(raw), "ms": round((time.perf_counter() - start) * 1000, 1),
                    "tokens": data.get("usage", {}).get("total_tokens")}
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--url", default="http://localhost:11434/v1")
    ap.add_argument("--out", default="auditor_blind.jsonl")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=50)
    ap.add_argument("--no-think", action="store_true")
    args = ap.parse_args()
    repo, out = core.Repo(args.repo), Path(args.out)
    texts = {core.norm(t): t for t in repo.items(core.SEEDS[0])["text"]}
    done = set()
    if out.exists():
        done = {core.norm(json.loads(line)["text"]) for line in out.read_text(encoding="utf-8").splitlines()}
    todo = [t for k, t in texts.items() if k not in done]
    print(f"{len(done)} saved, {len(todo)} to request")
    invalid = 0
    with out.open("a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
        for n, r in enumerate(pool.map(lambda t: ask(args, t), todo), 1):
            invalid += r["label"] == "INVALID"
            f.write(json.dumps({**r, "model": args.model}, ensure_ascii=False) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"{n}/{len(todo)}")
    print(f"done, {invalid} answers could not be parsed, saved to {out.resolve()}")


if __name__ == "__main__":
    main()
