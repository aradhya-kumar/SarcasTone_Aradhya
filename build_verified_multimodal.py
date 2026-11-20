
import os
import json
import pickle
import re
import numpy as np
import pandas as pd

# -----------------------------------
# 1. LOAD DATASETS
# -----------------------------------

pp = pd.read_csv(
    "MUStARD_Plus_Plus/mustard++_text.csv"
)

with open("MUStARD/data/sarcasm_data.json", "r") as f:
    original = json.load(f)

with open("MUStARD/data/audio_features.p", "rb") as f:
    audio = pickle.load(f, encoding="latin1")


# -----------------------------------
# 2. TEXT NORMALIZATION
# -----------------------------------

def normalize(text):
    return re.sub(r"\s+", " ", str(text)).strip().lower()


# -----------------------------------
# 3. SELECT VERIFIED SAMPLES
# -----------------------------------

targets = pp[pp["Sarcasm"].notna()].copy()

verified_rows = []
audio_stats = []
audio_sequences = []
audio_lengths = []

for _, row in targets.iterrows():

    sample_id = str(row["SCENE"])

    # Check whether original sample exists
    if sample_id not in original:
        continue

    if sample_id not in audio:
        continue

    original_sample = original[sample_id]

    # Verify exact text and label
    original_text = normalize(original_sample["utterance"])
    pp_text = normalize(row["SENTENCE"])

    original_label = int(original_sample["sarcasm"])
    pp_label = int(row["Sarcasm"])

    if original_text != pp_text:
        continue

    if original_label != pp_label:
        continue

    # Load corresponding audio features
    features = np.asarray(audio[sample_id], dtype=np.float32)

    if features.ndim != 2 or features.shape[0] != 283:
        raise ValueError(
            f"Unexpected audio shape for {sample_id}: {features.shape}"
        )

    if not np.isfinite(features).all():
        raise ValueError(
            f"Non-finite audio values found for {sample_id}"
        )

    # Preserve original number of frames
    length = features.shape[1]

    # Statistical representation: mean + standard deviation
    means = np.mean(features, axis=1)
    stds = np.std(features, axis=1)

    stats = np.concatenate([means, stds])

    # Pad sequence to 18 frames
    padded = np.zeros((283, 18), dtype=np.float32)
    padded[:, :length] = features

    # Store verified sample
    verified_rows.append({
        "id": sample_id,
        "text": row["SENTENCE"],
        "sarcasm": pp_label,
        "speaker": row["SPEAKER"],
        "show": row["SHOW"]
    })

    audio_stats.append(stats)
    audio_sequences.append(padded)
    audio_lengths.append(length)


# -----------------------------------
# 4. CONVERT TO ARRAYS
# -----------------------------------

dataset = pd.DataFrame(verified_rows)

labels = dataset["sarcasm"].to_numpy(dtype=np.int64)

audio_stats = np.asarray(audio_stats, dtype=np.float32)
audio_sequences = np.asarray(audio_sequences, dtype=np.float32)
audio_lengths = np.asarray(audio_lengths, dtype=np.int64)


# -----------------------------------
# 5. SAVE DATASET
# -----------------------------------

os.makedirs("processed", exist_ok=True)

dataset.to_csv(
    "processed/verified_multimodal.csv",
    index=False
)

np.savez_compressed(
    "processed/verified_multimodal_audio.npz",
    ids=dataset["id"].to_numpy(),
    audio_stats=audio_stats,
    audio_sequences=audio_sequences,
    audio_lengths=audio_lengths,
    labels=labels
)


# -----------------------------------
# 6. FINAL REPORT
# -----------------------------------

print("\n========== VERIFIED DATASET CREATED ==========")

print("Total verified samples:", len(dataset))
print("Text dataset shape:", dataset.shape)
print("Audio statistical features:", audio_stats.shape)
print("Audio sequences:", audio_sequences.shape)
print("Audio lengths:", audio_lengths.shape)
print("Labels:", labels.shape)

print("\nLabel distribution:")
print(dataset["sarcasm"].value_counts().sort_index())

print("\nMissing values:")
print(dataset.isnull().sum())

print("\nSaved files:")
print("processed/verified_multimodal.csv")
print("processed/verified_multimodal_audio.npz")

print("\n========== COMPLETE ==========")

