
import pickle
import json
import numpy as np

with open("MUStARD/data/split_indices.p", "rb") as f:
    splits = pickle.load(f, encoding="latin1")

with open("MUStARD/data/sarcasm_data.json", "r") as f:
    original = json.load(f)

original_ids = list(original.keys())

print("\n========== SPLIT SUMMARY ==========")

print("Original samples:", len(original_ids))
print("Number of folds:", len(splits))

for i, (train_idx, test_idx) in enumerate(splits):

    train_idx = np.asarray(train_idx)
    test_idx = np.asarray(test_idx)

    print(f"\nFOLD {i + 1}")

    print("Training samples:", len(train_idx))
    print("Testing samples:", len(test_idx))

    print("Train/test overlap:",
          len(set(train_idx) & set(test_idx)))

    print("Total unique indices:",
          len(set(train_idx) | set(test_idx)))

    print("Training index range:",
          train_idx.min(), "to", train_idx.max())

    print("Testing index range:",
          test_idx.min(), "to", test_idx.max())

    print("First 5 training IDs:",
          [original_ids[j] for j in train_idx[:5]])

    print("First 5 testing IDs:",
          [original_ids[j] for j in test_idx[:5]])

print("\n========== COMPLETE ==========")

