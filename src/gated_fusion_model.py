"""
SarcasTone: Multimodal Sarcasm Detection Using Text and Speech Prosody
Module: Gated Multimodal Fusion Architecture

This module implements advanced fusion mechanisms designed to overcome the
modality dominance problem where a large text model (BERT) overpowers the audio
features during naive concatenation.

Architectures included:
1. GatedMultimodalFusion: Uses a learnable sigmoid gate to dynamically weight
   text and audio representations for each sample.
2. IncongruityMultimodalFusion: Explicitly computes the semantic-prosodic
   difference (|text - audio|) and interaction (text * audio) to detect
   contradictions between what is said and how it is said.
"""

import torch
import torch.nn as nn
from transformers import AutoModel


class GatedMultimodalFusion(nn.Module):
    """
    Gated Multimodal Fusion Network.

    Instead of simple concatenation, this model computes a dynamic modality gate:
        z = sigmoid(W_g * [text_proj, audio_proj] + b_g)
    
    The gate dynamically controls how much information flows from each modality:
        fused = z * text_proj + (1 - z) * audio_proj

    If the text is ambiguous (e.g., 'Oh, wonderful'), the gate can suppress
    text confidence and allow speech prosody to dominate the classification.
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        audio_dim: int = 566,
        shared_dim: int = 128,
        num_classes: int = 2,
        dropout_rate: float = 0.3
    ):
        super().__init__()

        # 1. Text Encoder (BERT)
        self.bert = AutoModel.from_pretrained(model_name)
        text_dim = self.bert.config.hidden_size  # 768 for bert-base

        # 2. Project text representation to shared dimension
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, shared_dim),
            nn.BatchNorm1d(shared_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )

        # 3. Audio Encoder: 566 acoustic stats -> shared dimension
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, shared_dim),
            nn.BatchNorm1d(shared_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.7)
        )

        # 4. Modality Gating Mechanism
        # Takes both projected vectors and produces a gate vector z in [0, 1]^shared_dim
        self.gate = nn.Sequential(
            nn.Linear(shared_dim * 2, shared_dim),
            nn.Sigmoid()
        )

        # 5. Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(shared_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(64, num_classes)
        )

    def forward(self, input_ids, attention_mask, audio_features):
        # Text representation from BERT pooler output
        bert_output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        text_rep = bert_output.pooler_output  # (batch_size, 768)
        text_proj = self.text_proj(text_rep)  # (batch_size, shared_dim)

        # Audio representation from acoustic features
        audio_proj = self.audio_proj(audio_features)  # (batch_size, shared_dim)

        # Compute dynamic gating weights
        gate_input = torch.cat([text_proj, audio_proj], dim=1)
        z = self.gate(gate_input)  # (batch_size, shared_dim), values in (0, 1)

        # Gated fusion
        fused = z * text_proj + (1.0 - z) * audio_proj

        # Classification
        logits = self.classifier(fused)
        return logits, z


class IncongruityMultimodalFusion(nn.Module):
    """
    Sentiment-Prosody Incongruity Multimodal Network.

    Sarcasm is fundamentally a contradiction between literal meaning and tone.
    This model explicitly models incongruity by feeding:
    1. Projected Text (t)
    2. Projected Audio (a)
    3. Absolute Difference |t - a| (direct measure of contradiction)
    4. Element-wise Product t * a (measure of agreement / alignment)
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        audio_dim: int = 566,
        shared_dim: int = 128,
        num_classes: int = 2,
        dropout_rate: float = 0.3
    ):
        super().__init__()

        # Text Encoder
        self.bert = AutoModel.from_pretrained(model_name)
        text_dim = self.bert.config.hidden_size

        # Text Projection
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, shared_dim),
            nn.BatchNorm1d(shared_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )

        # Audio Projection
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, shared_dim),
            nn.BatchNorm1d(shared_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.7)
        )

        # Incongruity representation has size: shared_dim * 4
        # [t, a, |t - a|, t * a]
        fused_dim = shared_dim * 4

        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(64, num_classes)
        )

    def forward(self, input_ids, attention_mask, audio_features):
        bert_output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        text_rep = bert_output.pooler_output
        t = self.text_proj(text_rep)
        a = self.audio_proj(audio_features)

        # Explicit incongruity features
        diff = torch.abs(t - a)
        prod = t * a

        # Combine all four cues
        fused = torch.cat([t, a, diff, prod], dim=1)

        logits = self.classifier(fused)
        return logits

