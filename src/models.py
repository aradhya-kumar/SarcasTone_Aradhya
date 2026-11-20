"""
SarcasTone: Multimodal Sarcasm Detection Using Text and Speech Prosody
Model Definitions: All Improved Fusion Architectures

This file contains the model class definitions for:
1. GatedMultimodalFusion — Learned dynamic modality weighting
2. IncongruityMultimodalFusion — Explicit contradiction modeling

These are kept here as reference copies of what runs in Colab.
The actual training happens in Google Colab with GPU.
"""

import torch
import torch.nn as nn
from transformers import AutoModel

MODEL_NAME = "bert-base-uncased"
SHARED_DIM = 128


class GatedMultimodalFusion(nn.Module):
    """
    Gated Multimodal Fusion Network.

    Projects text (768-dim) and audio (566-dim) into a shared space,
    then uses a learned sigmoid gate to dynamically weight how much
    information flows from each modality per sample.

    Gate formula:
        z = sigmoid(W_g * [t_proj; a_proj] + b_g)
        fused = z * t_proj + (1 - z) * a_proj
    """

    def __init__(self, model_name=MODEL_NAME, shared_dim=SHARED_DIM):
        super().__init__()

        self.bert = AutoModel.from_pretrained(model_name)
        text_dim = self.bert.config.hidden_size  # 768

        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, shared_dim),
            nn.LayerNorm(shared_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.audio_proj = nn.Sequential(
            nn.Linear(566, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, shared_dim),
            nn.BatchNorm1d(shared_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        self.gate = nn.Sequential(
            nn.Linear(shared_dim * 2, shared_dim),
            nn.Sigmoid()
        )

        self.classifier = nn.Sequential(
            nn.Linear(shared_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 2)
        )

    def forward(self, input_ids, attention_mask, audio_features):
        bert_out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        t = self.text_proj(bert_out.pooler_output)
        a = self.audio_proj(audio_features)

        gate_input = torch.cat([t, a], dim=1)
        z = self.gate(gate_input)

        fused = z * t + (1.0 - z) * a
        logits = self.classifier(fused)
        return logits


class IncongruityMultimodalFusion(nn.Module):
    """
    Sentiment-Prosody Incongruity Network.

    Explicitly models the contradiction between text sentiment
    and speech prosody. Both modalities are projected into the
    same shared subspace before computing interaction terms.

    Fusion vector: [t, a, |t - a|, t * a]
    - |t - a| captures contradiction / mismatch
    - t * a captures agreement / alignment
    """

    def __init__(self, model_name=MODEL_NAME, shared_dim=SHARED_DIM):
        super().__init__()

        self.bert = AutoModel.from_pretrained(model_name)
        text_dim = self.bert.config.hidden_size  # 768

        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, shared_dim),
            nn.LayerNorm(shared_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.audio_proj = nn.Sequential(
            nn.Linear(566, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, shared_dim),
            nn.BatchNorm1d(shared_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        fused_dim = shared_dim * 4

        self.fusion_head = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 2)
        )

    def forward(self, input_ids, attention_mask, audio_features):
        bert_out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        t = self.text_proj(bert_out.pooler_output)
        a = self.audio_proj(audio_features)

        diff = torch.abs(t - a)
        prod = t * a
        fused = torch.cat([t, a, diff, prod], dim=1)

        logits = self.fusion_head(fused)
        return logits

