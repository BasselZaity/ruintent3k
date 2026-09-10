INTENT_CLASSES = [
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

IN_SCOPE_CLASSES = INTENT_CLASSES[:8]
NUM_CLASSES = len(INTENT_CLASSES)

INTENT_DESCRIPTIONS = {
    "BookOrOrder": "бронирование, заказ такси, столика, билетов, доставки еды",
    "SetReminder": "установка напоминания, будильника, таймера",
    "GetInformation": "запрос погоды, новостей, фактов, курса валют, определений",
    "SmartHomeControl": "управление умным домом: свет, температура, розетки, шторы",
    "Navigation": "маршруты, пробки, адреса, расстояния, время в пути",
    "PlayMedia": "воспроизведение музыки, подкастов, видео, радио",
    "CheckStatus": "проверка статуса заказа, рейса, посылки, баланса",
    "Communication": "звонки, сообщения, электронная почта",
    "OOS": "запросы вне области системы",
}

SPLIT = {"train": 280, "val": 60, "test": 60}

STAGE1 = {
    "bert_model": "DeepPavlov/rubert-base-cased",
    "cnn_channels": 256,
    "cnn_kernels": [2, 3, 4],
    "lstm_hidden": 256,
    "lstm_layers": 2,
    "dropout": 0.3,
    "dense_dims": [1280, 512, 256],
    "max_len": 64,
    "batch_size": 32,
    "seeds": [42, 7, 13, 21, 99],
    "phases": [
        {"epochs": 5,  "lr_head": 1e-4, "lr_bert": 0.0,  "unfreeze": 0},
        {"epochs": 9,  "lr_head": 1e-4, "lr_bert": 2e-5, "unfreeze": 2},
        {"epochs": 20, "lr_head": 1e-4, "lr_bert": 2e-5, "unfreeze": "all"},
    ],
    "patience": 7,
}

BASELINES = {
    "mbert":      "bert-base-multilingual-cased",
    "xlmr":       "xlm-roberta-base",
    "distilbert": "distilbert-base-multilingual-cased",
    "minilm":     "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "rubert":     "DeepPavlov/rubert-base-cased",
    "labse":      "sentence-transformers/LaBSE",
}

STAGE2 = {
    "ollama_url":   "http://localhost:11434/api/generate",
    "temperature":  0.0,
    "max_tokens":   50,
    "models": {
        "qwen3_14b":   "qwen3:14b",
        "qwen3_8b":    "qwen3:8b",
        "qwen3_1_7b":  "qwen3:1.7b",
        "llama3_2":    "llama3.2",
        "llama3":      "llama3",
        "mistral":     "mistral",
        "mixtral":     "mixtral",
    },
}

ROUTER = {
    "thresholds": [0.5, 0.6, 0.7, 0.75, 0.8, 0.9],
    "default_threshold": 0.75,
    "default_stage2": "qwen3:14b",
}

OLLAMA_GENERATE_MODEL = "qwen2.5:7b"
DATA_DIR = "data"
MODELS_DIR = "saved_models"
RESULTS_DIR = "results"
