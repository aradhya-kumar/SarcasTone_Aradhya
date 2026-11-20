import json
import pickle
import numpy as np
import pandas as pd

# -----------------------------------
# 1. Load original MUStARD data
# -----------------------------------

with open("MUStARD/data/sarcasm_data.json", "r") as f:
    original_data = json.load(f)

original_ids = list(original_data.keys())

# -----------------------------------
# 2. Load verified multimodal dataset
# -----------------------------------

csv_path = "processed/verified_multimodal.csv"
df = pd.read_csv(csv_path)

verified_ids = df["id"].astype(str).tolist()

print("\n========== DATASET CHECK ==========")
print("Original samples:", len(original_ids))
print("Verified samples:", len(verified_ids))
print("Duplicate verified IDs:", df["id"].duplicated().sum())

# -----------------------------------
# 3. Validate IDs
# -----------------------------------

if len(verified_ids) != len(set(verified_ids)):
    raise ValueError("Duplicate IDs found in verified dataset!")

original_id_set = set(original_ids)

unknown_ids = [
    sample_id for sample_id in verified_ids
    if sample_id not in original_id_set
]

if unknown_ids:
    raise ValueError(f"Unknown IDs found: {unknown_ids[:10]}")

# -----------------------------------
# 4. Validate labels
# -----------------------------------

label_mismatches = []

for _, row in df.iterrows():
    sample_id = str(row["id"])

    original_label = int(original_data[sample_id]["sarcasm"])
    verified_label = int(row["sarcasm"])

    if original_label != verified_label:
        label_mismatches.append(sample_id)

if label_mismatches:
    raise ValueError(
        f"Label mismatches found: {label_mismatches[:10]}"
    )

print("All verified IDs exist in original dataset.")
print("All verified labels match original labels.")

# -----------------------------------
# 5. Map original IDs to verified rows
# -----------------------------------

verified_position = {
    sample_id: index
    for index, sample_id in enumerate(verified_ids)
}

# -----------------------------------
# 6. Load original five folds
# -----------------------------------

with open("MUStARD/data/split_indices.p", "rb") as f:
    original_folds = pickle.load(f, encoding="latin1")

verified_folds = []

for fold_number, (train_idx, test_idx) in enumerate(
    original_folds, start=1
):

    # Convert original indices into sample IDs
    train_ids = [original_ids[i] for i in train_idx]
    test_ids = [original_ids[i] for i in test_idx]

    # Keep only samples present in verified dataset
    train_indices = [
        verified_position[sample_id]
        for sample_id in train_ids
        if sample_id in verified_position
    ]

    test_indices = [
        verified_position[sample_id]
        for sample_id in test_ids
        if sample_id in verified_position
    ]

    train_indices = np.array(train_indices, dtype=np.int64)
    test_indices = np.array(test_indices, dtype=np.int64)

    # Validate fold
    overlap = set(train_indices) & set(test_indices)
    total_unique = len(set(train_indices) | set(test_indices))

    if overlap:
        raise ValueError(f"Overlap found in fold {fold_number}")

    if total_unique != len(df):
        raise ValueError(
            f"Missing samples in fold {fold_number}: "
            f"{len(df) - total_unique}"
        )

    verified_folds.append((train_indices, test_indices))

    print(f"\nFOLD {fold_number}")
    print("Training samples:", len(train_indices))
    print("Testing samples:", len(test_indices))
    print("Overlap:", len(overlap))
    print("Total unique samples:", total_unique)

# -----------------------------------
# 7. Save verified folds
# -----------------------------------

with open(
    "processed/verified_folds.p",
    "wb"
) as f:
    pickle.dump(verified_folds, f)

print("\n========== SUCCESS ==========")
print("Verified folds saved successfully!")
print("Location: MUStARD/processed/verified_folds.p")
