import torch
import torch.nn as nn
from transformers import AutoModel

from config import STAGE1, NUM_CLASSES


class CNNBiLSTMClassifier(nn.Module):
    def __init__(
        self,
        bert_name: str = STAGE1["bert_model"],
        cnn_channels: int = STAGE1["cnn_channels"],
        cnn_kernels: list = STAGE1["cnn_kernels"],
        lstm_hidden: int = STAGE1["lstm_hidden"],
        lstm_layers: int = STAGE1["lstm_layers"],
        dropout: float = STAGE1["dropout"],
        num_classes: int = NUM_CLASSES,
    ):
        super().__init__()
        self.bert = AutoModel.from_pretrained(bert_name)
        bert_dim = self.bert.config.hidden_size

        self.convs = nn.ModuleList([
            nn.Conv1d(bert_dim, cnn_channels, kernel_size=k, padding=k // 2)
            for k in cnn_kernels
        ])
        cnn_out_dim = cnn_channels * len(cnn_kernels)

        self.bilstm = nn.LSTM(
            bert_dim,
            lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        lstm_out_dim = lstm_hidden * 2

        combined_dim = cnn_out_dim + lstm_out_dim
        dense_dims = STAGE1["dense_dims"]

        layers = []
        in_dim = combined_dim
        for d in dense_dims[1:]:
            layers += [nn.Linear(in_dim, d), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = d
        layers.append(nn.Linear(in_dim, num_classes))
        self.head = nn.Sequential(*layers)

        self.dropout = nn.Dropout(dropout)
        self.temperature = nn.Parameter(torch.ones(1))

    def encode(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        H = out.last_hidden_state

        x_t = H.transpose(1, 2)
        cnn_feats = []
        for conv in self.convs:
            c = torch.relu(conv(x_t))
            c = c.max(dim=2).values
            cnn_feats.append(c)
        f_cnn = torch.cat(cnn_feats, dim=1)

        lstm_out, (hn, _) = self.bilstm(H)
        f_lstm = torch.cat([hn[-2], hn[-1]], dim=1)

        f = torch.cat([f_cnn, f_lstm], dim=1)
        return self.dropout(f)

    def forward(self, input_ids, attention_mask, calibrate: bool = False):
        f = self.encode(input_ids, attention_mask)
        logits = self.head(f)
        if calibrate:
            logits = logits / self.temperature.clamp(min=1e-3)
        return logits

    def predict_proba(self, input_ids, attention_mask):
        logits = self.forward(input_ids, attention_mask, calibrate=True)
        return torch.softmax(logits, dim=-1)

    def freeze_bert(self):
        for p in self.bert.parameters():
            p.requires_grad = False

    def unfreeze_bert_top_n(self, n: int):
        for p in self.bert.parameters():
            p.requires_grad = False
        layers = self.bert.encoder.layer
        for layer in layers[-n:]:
            for p in layer.parameters():
                p.requires_grad = True
        for p in self.bert.pooler.parameters():
            p.requires_grad = True

    def unfreeze_bert_all(self):
        for p in self.bert.parameters():
            p.requires_grad = True


class TransformerClassifier(nn.Module):
    """Baseline: any HuggingFace encoder + linear head."""

    def __init__(self, model_name: str, num_classes: int = NUM_CLASSES, dropout: float = 0.1):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, input_ids, attention_mask, calibrate: bool = False):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        logits = self.classifier(self.dropout(cls))
        if calibrate:
            logits = logits / self.temperature.clamp(min=1e-3)
        return logits

    def predict_proba(self, input_ids, attention_mask):
        return torch.softmax(self.forward(input_ids, attention_mask, calibrate=True), dim=-1)

    def freeze_bert(self):
        for p in self.bert.parameters():
            p.requires_grad = False

    def unfreeze_bert_top_n(self, n: int):
        for p in self.bert.parameters():
            p.requires_grad = False
        layers = self.bert.encoder.layer
        for layer in layers[-n:]:
            for p in layer.parameters():
                p.requires_grad = True
        for p in self.bert.pooler.parameters():
            p.requires_grad = True

    def unfreeze_bert_all(self):
        for p in self.bert.parameters():
            p.requires_grad = True
