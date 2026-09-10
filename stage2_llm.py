"""
Stage 2: Ollama LLM fallback for intent routing.
Supports qwen3, llama3, mistral, and any other Ollama model.
"""

import re
import time
from typing import Optional

import requests

from config import INTENT_CLASSES, IN_SCOPE_CLASSES, STAGE2

OLLAMA_URL = STAGE2["ollama_url"]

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
- Ответь ТОЛЬКО английским названием класса из списка выше (одним словом, без перевода)
- Например: BookOrOrder, Navigation, PlayMedia, OOS — и ничего больше
- Если запрос не подходит ни к одному классу — ответь: OOS
- Никаких объяснений, никакого перевода, только английское название класса"""

ROUTING_PROMPT = """Фраза пользователя: "{utterance}"

Классификатор предложил следующие варианты (в порядке уверенности):
1. {c1} (уверенность: {p1:.1%})
2. {c2} (уверенность: {p2:.1%})
3. {c3} (уверенность: {p3:.1%})

Если ни один из предложенных вариантов не подходит — выбери наиболее подходящий из полного списка классов или ответь OOS.

Ответь одним словом — названием класса:"""


def list_ollama_models(url: str = "http://localhost:11434/api/tags") -> list[str]:
    try:
        r = requests.get(url, timeout=5)
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []


def call_ollama(
    prompt: str,
    model: str,
    system: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: int = 50,
    url: str = OLLAMA_URL,
    timeout: int = 60,
) -> tuple[str, float]:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
            "think": False,
        },
    }
    if system:
        payload["system"] = system

    t0 = time.perf_counter()
    r = requests.post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return r.json()["response"].strip(), elapsed_ms


RU_ALIASES = {
    "букорордер": "BookOrOrder", "заказ": "BookOrOrder", "бронирование": "BookOrOrder",
    "сетремайндер": "SetReminder", "напоминание": "SetReminder", "будильник": "SetReminder", "таймер": "SetReminder",
    "гетинформейшн": "GetInformation", "информация": "GetInformation", "погода": "GetInformation",
    "смартхомеконтрол": "SmartHomeControl", "умныйдом": "SmartHomeControl", "умный": "SmartHomeControl",
    "навигейшн": "Navigation", "навигация": "Navigation", "маршрут": "Navigation",
    "плеймедиа": "PlayMedia", "музыка": "PlayMedia", "медиа": "PlayMedia",
    "чекстатус": "CheckStatus", "статус": "CheckStatus",
    "коммьюникейшн": "Communication", "общение": "Communication", "звонок": "Communication",
}


def _strip_thinking(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return text.strip()


def parse_intent(response: str) -> str:
    response = _strip_thinking(response)
    response_clean = response.strip().split("\n")[0].strip()

    for cls in INTENT_CLASSES:
        if re.search(r"\b" + re.escape(cls) + r"\b", response_clean, re.IGNORECASE):
            return cls

    if any(w in response_clean.lower() for w in ["вне", "out-of-scope", "oos", "unknown", "неизвестно", "другое"]):
        return "OOS"

    for w in response_clean.split():
        for cls in INTENT_CLASSES:
            if cls.lower() in w.lower():
                return cls

    response_lower = response_clean.lower().replace(" ", "").replace("-", "").replace("_", "")
    for ru_key, cls in RU_ALIASES.items():
        if ru_key in response_lower:
            return cls

    return "OOS"


def route_utterance(
    utterance: str,
    top3_classes: list[str],
    top3_probs: list[float],
    model: str,
) -> tuple[str, float]:
    prompt = ROUTING_PROMPT.format(
        utterance=utterance,
        c1=top3_classes[0], p1=top3_probs[0],
        c2=top3_classes[1], p2=top3_probs[1],
        c3=top3_classes[2], p3=top3_probs[2],
    )
    response, latency_ms = call_ollama(
        prompt=prompt,
        model=model,
        system=SYSTEM_PROMPT,
        temperature=STAGE2["temperature"],
        max_tokens=STAGE2["max_tokens"],
    )
    predicted = parse_intent(response)
    return predicted, latency_ms


def zero_shot_classify(utterance: str, model: str) -> tuple[str, float]:
    prompt = f'Фраза: "{utterance}"\n\nОпредели намерение (ответь одним словом — названием класса):'
    response, latency_ms = call_ollama(
        prompt=prompt,
        model=model,
        system=SYSTEM_PROMPT,
        temperature=STAGE2["temperature"],
        max_tokens=STAGE2["max_tokens"],
    )
    return parse_intent(response), latency_ms


def evaluate_stage2_zero_shot(
    records: list[dict],
    model: str,
    verbose: bool = False,
) -> dict:
    from sklearn.metrics import f1_score, accuracy_score

    preds, labels = [], []
    latencies = []
    label2id = {c: i for i, c in enumerate(INTENT_CLASSES)}

    for i, rec in enumerate(records):
        pred, lat = zero_shot_classify(rec["text"], model)
        if pred not in INTENT_CLASSES:
            pred = "OOS"
        preds.append(label2id[pred])
        labels.append(label2id[rec["label"]])
        latencies.append(lat)
        if verbose and (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(records)}  avg_lat={sum(latencies)/len(latencies):.0f}ms")

    oos_id = label2id["OOS"]
    oos_labels_bin = [1 if l == oos_id else 0 for l in labels]
    oos_preds_bin  = [1 if p == oos_id else 0 for p in preds]

    return {
        "f1_weighted": round(f1_score(labels, preds, average="weighted", zero_division=0) * 100, 2),
        "f1_macro":    round(f1_score(labels, preds, average="macro",    zero_division=0) * 100, 2),
        "accuracy":    round(accuracy_score(labels, preds) * 100, 2),
        "oos_f1":      round(f1_score(oos_labels_bin, oos_preds_bin, zero_division=0) * 100, 2),
        "latency_ms":  round(sum(latencies) / len(latencies), 1),
        "preds":  preds,
        "labels": labels,
    }
