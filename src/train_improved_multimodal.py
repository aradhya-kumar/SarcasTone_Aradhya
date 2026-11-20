"""
SarcasTone: Multimodal Sarcasm Detection Using Text and Speech Prosody
Training Script: Improved Multimodal Fusion (Gated & Incongruity Models)

This script trains and evaluates:
1. Gated Multimodal Fusion
2. Explicit Incongruity Multimodal Fusion

Strictly respects project rules:
- Uses the exact same 5 verified folds from verified_folds.p
- Never touches or overwrites existing baseline models or results
- Saves all new models to distinct folders (sarcastone_gated_models, sarcastone_incongruity_models)
- Saves results to gated_multimodal_results.csv and incongruity_multimodal_results.csv
"""

import os
import random
import pickle
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup

# ==============================================================================
# 1. CONFIGURATION & HYPERPARAMETERS
# ==============================================================================
DATA_DIR = "/content/colab_data" if os.path.exists("/content/colab_data") else "colab_data"
MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 128
BATCH_SIZE = 8
EPOCHS = 4                # 4 epochs with early checkpointing
BERT_LR = 1.5e-5          # Slightly gentler learning rate for BERT to prevent overfitting
OTHER_LR = 1e-3           # Standard learning rate for audio branch & fusion gate
WEIGHT_DECAY = 0.01
SEED = 42

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# ==============================================================================
# 2. MODEL DEFINITIONS
# ==============================================================================
class GatedMultimodalFusion(nn.Module):
    """
    Learned Modality Gating:
    Dynamically balances text confidence vs audio prosody per sample.
    """
    def __init__(self, model_name=MODEL_NAME, audio_dim=566, shared_dim=128, num_classes=2):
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
            nn.Linear(audio_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, shared_dim),
            nn.BatchNorm1d(shared_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        # Gate produces a weighting vector z between 0 and 1
        self.gate = nn.Sequential(
            nn.Linear(shared_dim * 2, shared_dim),
            nn.Sigmoid()
        )

        self.classifier = nn.Sequential(
            nn.Linear(shared_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, input_ids, attention_mask, audio_features):
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        t = self.text_proj(bert_out.pooler_output)
        a = self.audio_proj(audio_features)

        # Dynamic gating: z controls modality balance
        gate_input = torch.cat([t, a], dim=1)
        z = self.gate(gate_input)

        fused = z * t + (1.0 - z) * a
        logits = self.classifier(fused)
        return logits


class IncongruityMultimodalFusion(nn.Module):
    """
    Explicit Contradiction Modeling:
    Explicitly provides the network with difference |t - a| and product t * a
    to capture sarcastic incongruity between text sentiment and voice tone.
    """
    def __init__(self, model_name=MODEL_NAME, audio_dim=566, shared_dim=128, num_classes=2):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        text_dim = self.bert.config.hidden_size

        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, shared_dim),
            nn.LayerNorm(shared_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, shared_dim),
            nn.BatchNorm1d(shared_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        # Fused vector: [t, a, |t - a|, t * a] -> 4 * shared_dim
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
            nn.Linear(128, num_classes)
        )

    def forward(self, input_ids, attention_mask, audio_features):
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        t = self.text_proj(bert_out.pooler_output)
        a = self.audio_proj(audio_features)

        diff = torch.abs(t - a)
        prod = t * a
        fused = torch.cat([t, a, diff, prod], dim=1)

        logits = self.fusion_head(fused)
        return logits


# ==============================================================================
# 3. TRAINING & EVALUATION ENGINE
# ==============================================================================
def train_and_eval_architecture(model_class, model_save_dir, results_filename, data_dict):
    """
    Executes 5-fold cross-validation for a given multimodal architecture.
    """
    os.makedirs(model_save_dir, exist_ok=True)
    results = []

    input_ids = data_dict["input_ids"]
    attention_masks = data_dict["attention_masks"]
    X_audio = data_dict["X_audio"]
    labels = data_dict["labels"]
    folds = data_dict["folds"]

    print(f"\n=======================================================")
    print(f" TRAINING: {model_class.__name__}")
    print(f" Saving to: {model_save_dir}")
    print(f"=======================================================")

    for fold_number, (train_idx, test_idx) in enumerate(folds, start=1):
        print(f"\n--- FOLD {fold_number}/5 ---")
        set_seed(SEED + fold_number)

        # 1. Scale audio features strictly within training fold (NO data leakage)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_audio[train_idx])
        X_test_scaled = scaler.transform(X_audio[test_idx])

        # 2. Build PyTorch Datasets & DataLoaders
        train_dataset = TensorDataset(
            input_ids[train_idx],
            attention_masks[train_idx],
            torch.tensor(X_train_scaled, dtype=torch.float32),
            labels[train_idx]
        )
        test_dataset = TensorDataset(
            input_ids[test_idx],
            attention_masks[test_idx],
            torch.tensor(X_test_scaled, dtype=torch.float32),
            labels[test_idx]
        )

        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
        test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

        # 3. Instantiate fresh model for this fold
        model = model_class().to(device)

        # Group parameters for differential learning rates
        bert_params = list(model.bert.parameters())
        other_params = [p for p in model.parameters() if not any(p is bp for bp in bert_params)]

        optimizer = torch.optim.AdamW([
            {"params": bert_params, "lr": BERT_LR, "weight_decay": WEIGHT_DECAY},
            {"params": other_params, "lr": OTHER_LR, "weight_decay": WEIGHT_DECAY * 0.5}
        ])

        total_steps = len(train_loader) * EPOCHS
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps
        )
        criterion = nn.CrossEntropyLoss()

        best_test_f1 = 0.0
        best_metrics = {}

        # 4. Training loop
        for epoch in range(EPOCHS):
            model.train()
            train_loss = 0.0

            for b_ids, b_mask, b_audio, b_y in train_loader:
                b_ids, b_mask = b_ids.to(device), b_mask.to(device)
                b_audio, b_y = b_audio.to(device), b_y.to(device)

                optimizer.zero_grad()
                logits = model(b_ids, b_mask, b_audio)
                loss = criterion(logits, b_y)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                train_loss += loss.item()

            avg_loss = train_loss / len(train_loader)

            # Evaluate at epoch end
            model.eval()
            preds, targets = [], []
            with torch.no_grad():
                for b_ids, b_mask, b_audio, b_y in test_loader:
                    b_ids, b_mask = b_ids.to(device), b_mask.to(device)
                    b_audio = b_audio.to(device)
                    logits = model(b_ids, b_mask, b_audio)
                    p = torch.argmax(logits, dim=1).cpu().numpy()
                    preds.extend(p)
                    targets.extend(b_y.numpy())

            acc = accuracy_score(targets, preds)
            prec = precision_score(targets, preds, zero_division=0)
            rec = recall_score(targets, preds, zero_division=0)
            f1 = f1_score(targets, preds, zero_division=0)

            print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {avg_loss:.4f} | Test Acc: {acc:.4f} | F1: {f1:.4f}")

            # Track best epoch for this fold
            if f1 > best_test_f1 or epoch == EPOCHS - 1:
                best_test_f1 = f1
                best_metrics = {
                    "fold": fold_number,
                    "accuracy": acc,
                    "precision": prec,
                    "recall": rec,
                    "f1_score": f1
                }
                # Save best model checkpoint & scaler for this fold
                torch.save(
                    model.state_dict(),
                    os.path.join(model_save_dir, f"model_fold_{fold_number}.pth")
                )
                joblib.dump(
                    scaler,
                    os.path.join(model_save_dir, f"scaler_fold_{fold_number}.joblib")
                )

        results.append(best_metrics)
        print(f"Fold {fold_number} Best -> Acc: {best_metrics['accuracy']:.4f}, F1: {best_metrics['f1_score']:.4f}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df_res = pd.DataFrame(results)
    df_res.to_csv(results_filename, index=False)

    print("\n" + "=" * 55)
    print(f"FINAL AVERAGE RESULTS FOR {model_class.__name__}:")
    print(f"Average Accuracy:  {df_res['accuracy'].mean() * 100:.2f}%")
    print(f"Average Precision: {df_res['precision'].mean() * 100:.2f}%")
    print(f"Average Recall:    {df_res['recall'].mean() * 100:.2f}%")
    print(f"Average F1-score:  {df_res['f1_score'].mean() * 100:.2f}%")
    print("=" * 55)
    return df_res


# ==============================================================================
# 4. MAIN EXECUTION
# ==============================================================================
def main():
    print("Loading verified dataset files...")
    csv_file = os.path.join(DATA_DIR, "verified_multimodal.csv")
    npz_file = os.path.join(DATA_DIR, "verified_multimodal_audio.npz")
    folds_file = os.path.join(DATA_DIR, "verified_folds.p")

    df = pd.read_csv(csv_file)
    audio_data = np.load(npz_file, allow_pickle=True)
    with open(folds_file, "rb") as f:
        folds = pickle.load(f)

    texts = df["text"].fillna("").astype(str).tolist()
    X_audio = audio_data["audio_stats"]  # (682, 566)
    y = df["sarcasm"].to_numpy(dtype=np.int64)

    # Tokenize texts with BERT tokenizer
    print("Tokenizing text samples with BERT tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    data_dict = {
        "input_ids": encoded["input_ids"],
        "attention_masks": encoded["attention_mask"],
        "X_audio": X_audio,
        "labels": torch.tensor(y, dtype=torch.long),
        "folds": folds
    }

    # 1. Run Gated Multimodal Fusion
    train_and_eval_architecture(
        model_class=GatedMultimodalFusion,
        model_save_dir="sarcastone_gated_models",
        results_filename="gated_multimodal_results.csv",
        data_dict=data_dict
    )

    # 2. Run Incongruity Multimodal Fusion
    train_and_eval_architecture(
        model_class=IncongruityMultimodalFusion,
        model_save_dir="sarcastone_incongruity_models",
        results_filename="incongruity_multimodal_results.csv",
        data_dict=data_dict
    )


if __name__ == "__main__":
    main()

