"""
SarcasTone: Multimodal Sarcasm Detection Using Text and Speech Prosody
Experiment 1: Late Fusion / Decision-Level Ensembling

Purpose:
Test whether combining predictions from the already-trained Text BERT and
Audio MLP models improves performance over either individual modality,
WITHOUT retraining anything.

Method:
    P_fused(sarcasm) = alpha * P_audio(sarcasm) + (1 - alpha) * P_bert(sarcasm)
    y_pred = 1 if P_fused >= 0.5 else 0

Alpha selection:
    We use a FIXED alpha = 0.5 (equal weighting) as the primary result.
    This avoids any risk of overfitting the fusion weight.
    We additionally report results for a few predefined alpha values
    (0.3, 0.4, 0.5, 0.6, 0.7) for analysis, but the primary reported
    result is always alpha = 0.5.

Note on probabilities:
    Softmax converts logits to normalized scores in [0, 1] that sum to 1.
    These are NOT truly calibrated probabilities in the statistical sense
    (that would require Platt scaling or isotonic regression). We use
    the softmax outputs as-is for weighted averaging.

Anti-leakage:
    Uses the EXACT verified 5-fold splits.
    Each fold's BERT model and Audio MLP were trained on that fold's
    training set. We evaluate ONLY on the held-out test fold.
    No weights are selected using test-fold labels.
"""

import os
import pickle
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ==============================================================================
# 1. PATHS (auto-detect Colab vs local)
# ==============================================================================
if os.path.exists("/content/colab_data"):
    # Google Colab environment
    DATA_DIR = "/content/colab_data"
    BERT_MODELS_DIR = "/content/sarcastone_models"
    AUDIO_MODELS_DIR = "/content/sarcastone_audio_models"
else:
    # Local environment (uses backup directory)
    DATA_DIR = "colab_data"
    backup_base = os.path.expanduser(
        "~/Documents/sarcastone models/SarcasTone_backup"
    )
    BERT_MODELS_DIR = os.path.join(backup_base, "sarcastone_models")
    AUDIO_MODELS_DIR = os.path.join(backup_base, "sarcastone_audio_models")

OUTPUT_CSV = "late_fusion_results.csv"
MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 128
BATCH_SIZE = 16

# Fixed alpha values to evaluate
# alpha = 1.0 means pure audio, alpha = 0.0 means pure text
PRIMARY_ALPHA = 0.5
ANALYSIS_ALPHAS = [0.3, 0.4, 0.5, 0.6, 0.7]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# 2. HELPER: Get softmax scores from BERT
# ==============================================================================
def get_bert_scores(model, tokenizer, texts, batch_size=16):
    """
    Runs inference through a fine-tuned BERT model and returns
    softmax scores (NOT calibrated probabilities) for each class.

    Returns:
        numpy array of shape (num_samples, 2)
        Column 0 = score for non-sarcastic
        Column 1 = score for sarcastic
    """
    model.eval()
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    dataset = TensorDataset(
        encoded["input_ids"],
        encoded["attention_mask"]
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_scores = []
    with torch.no_grad():
        for batch_ids, batch_mask in loader:
            batch_ids = batch_ids.to(device)
            batch_mask = batch_mask.to(device)

            outputs = model(
                input_ids=batch_ids,
                attention_mask=batch_mask
            )

            scores = F.softmax(outputs.logits, dim=1).cpu().numpy()
            all_scores.append(scores)

    return np.vstack(all_scores)


# ==============================================================================
# 3. MAIN EXPERIMENT
# ==============================================================================
def run_late_fusion():
    print("=" * 60)
    print("EXPERIMENT 1: LATE FUSION (FIXED ALPHA, NO WEIGHT TUNING)")
    print("=" * 60)

    # Load verified dataset
    df = pd.read_csv(os.path.join(DATA_DIR, "verified_multimodal.csv"))
    audio_data = np.load(
        os.path.join(DATA_DIR, "verified_multimodal_audio.npz"),
        allow_pickle=True
    )
    with open(os.path.join(DATA_DIR, "verified_folds.p"), "rb") as f:
        folds = pickle.load(f)

    all_texts = df["text"].fillna("").astype(str).tolist()
    X_audio_all = audio_data["audio_stats"]  # (682, 566)
    y_all = df["sarcasm"].to_numpy(dtype=np.int64)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print(f"Device: {device}")
    print(f"Primary alpha: {PRIMARY_ALPHA}")
    print(f"Analysis alphas: {ANALYSIS_ALPHAS}")

    # Store results for each fold at each alpha
    primary_results = []
    alpha_analysis = {a: [] for a in ANALYSIS_ALPHAS}

    for fold_num, (train_idx, test_idx) in enumerate(folds, start=1):
        print(f"\n--- FOLD {fold_num}/5 ---")

        # Load this fold's trained models
        bert_path = os.path.join(
            BERT_MODELS_DIR, f"bert_fold_{fold_num}"
        )
        audio_path = os.path.join(
            AUDIO_MODELS_DIR, f"audio_fold_{fold_num}.joblib"
        )

        bert_model = AutoModelForSequenceClassification.from_pretrained(
            bert_path
        ).to(device)
        bert_model.eval()

        audio_pipeline = joblib.load(audio_path)

        # Get test-fold predictions from both models
        test_texts = [all_texts[i] for i in test_idx]
        X_test_audio = X_audio_all[test_idx]
        y_test = y_all[test_idx]

        scores_bert = get_bert_scores(
            bert_model, tokenizer, test_texts, BATCH_SIZE
        )
        scores_audio = audio_pipeline.predict_proba(X_test_audio)

        # Evaluate at each predefined alpha
        for alpha in ANALYSIS_ALPHAS:
            fused_sarcasm_score = (
                alpha * scores_audio[:, 1]
                + (1.0 - alpha) * scores_bert[:, 1]
            )
            y_pred = (fused_sarcasm_score >= 0.5).astype(int)

            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)

            alpha_analysis[alpha].append({
                "fold": fold_num,
                "alpha": alpha,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1_score": f1
            })

            if alpha == PRIMARY_ALPHA:
                primary_results.append({
                    "fold": fold_num,
                    "alpha": alpha,
                    "accuracy": acc,
                    "precision": prec,
                    "recall": rec,
                    "f1_score": f1
                })

                print(
                    f"  alpha={alpha:.1f} -> "
                    f"Acc: {acc:.4f} | "
                    f"Prec: {prec:.4f} | "
                    f"Rec: {rec:.4f} | "
                    f"F1: {f1:.4f}"
                )

        # Free memory
        del bert_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 4. RESULTS
    # ------------------------------------------------------------------

    # Save primary results (alpha = 0.5)
    primary_df = pd.DataFrame(primary_results)
    primary_df.to_csv(OUTPUT_CSV, index=False)

    print("\n" + "=" * 60)
    print(f"PRIMARY RESULT: LATE FUSION (alpha = {PRIMARY_ALPHA})")
    print("=" * 60)
    print(primary_df.to_string(index=False))

    avg = primary_df[["accuracy", "precision", "recall", "f1_score"]].mean()
    print(f"\n5-Fold Average:")
    print(f"  Accuracy:  {avg['accuracy'] * 100:.2f}%")
    print(f"  Precision: {avg['precision'] * 100:.2f}%")
    print(f"  Recall:    {avg['recall'] * 100:.2f}%")
    print(f"  F1-score:  {avg['f1_score'] * 100:.2f}%")

    # Alpha sensitivity analysis
    print("\n" + "-" * 60)
    print("ALPHA SENSITIVITY ANALYSIS (average across 5 folds):")
    print("-" * 60)
    print(f"{'Alpha':<8} | {'Audio %':<9} | {'Text %':<9} | "
          f"{'Accuracy':<10} | {'F1-score':<10}")
    print("-" * 60)

    for alpha in ANALYSIS_ALPHAS:
        fold_metrics = alpha_analysis[alpha]
        mean_acc = np.mean([r["accuracy"] for r in fold_metrics])
        mean_f1 = np.mean([r["f1_score"] for r in fold_metrics])
        marker = " <-- primary" if alpha == PRIMARY_ALPHA else ""
        print(
            f"{alpha:<8.1f} | {alpha*100:<9.0f} | "
            f"{(1-alpha)*100:<9.0f} | "
            f"{mean_acc*100:<10.2f} | {mean_f1*100:<10.2f}{marker}"
        )

    # Comparison table
    print("\n" + "=" * 60)
    print("BENCHMARK COMPARISON")
    print("=" * 60)
    print(f"{'Model':<26} | {'Accuracy':<10} | {'F1-score':<10}")
    print("-" * 60)
    print(f"{'Text-only BERT':<26} | {'66.72%':<10} | {'65.06%':<10}")
    print(f"{'Audio-only MLP':<26} | {'67.63%':<10} | {'67.92%':<10}")
    print(f"{'Baseline Concat Fusion':<26} | {'66.87%':<10} | {'66.18%':<10}")
    acc_str = f"{avg['accuracy']*100:.2f}%"
    f1_str = f"{avg['f1_score']*100:.2f}%"
    print(
        f"{'Late Fusion (a=0.5)':<26} | "
        f"{acc_str:<10} | "
        f"{f1_str:<10}"
    )
    print("=" * 60)

    return primary_df


if __name__ == "__main__":
    run_late_fusion()
