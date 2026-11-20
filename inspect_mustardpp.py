
import pandas as pd
import json
import re
from pathlib import Path

# Paths to both datasets
pp_path = Path("MUStARD_Plus_Plus/mustard++_text.csv")
original_path = Path("MUStARD/data/sarcasm_data.json")

# Load MUStARD++
pp = pd.read_csv(pp_path)

# Keep only target utterances
targets = pp[pp["KEY"].astype(str).str.endswith("_u")].copy()

# Verify labels
targets["Sarcasm"] = pd.to_numeric(
    targets["Sarcasm"], errors="coerce"
)

# Load original MUStARD
with open(original_path, "r", encoding="utf-8") as f:
    original = json.load(f)

# Normalize text for overlap checking
def normalize(text):
    return re.sub(r"\s+", " ", str(text)).strip().lower()

# Original utterances and labels
original_samples = {
    (normalize(item["utterance"]), int(item["sarcasm"]))
    for item in original.values()
}

# MUStARD++ utterances and labels
pp_samples = {
    (normalize(row["SENTENCE"]), int(row["Sarcasm"]))
    for _, row in targets.iterrows()
}

# Compare datasets
overlap = original_samples & pp_samples

print("\n========== MUStARD++ REPORT ==========")

print("Total CSV rows:", len(pp))
print("Target utterances:", len(targets))
print("Context rows:", len(pp) - len(targets))

print("\nSarcasm distribution:")
print(targets["Sarcasm"].value_counts().sort_index())

print("\nOriginal MUStARD samples:", len(original))
print("Matching original samples:", len(overlap))
print("Original samples not matched:", len(original_samples - pp_samples))

print("\nDuplicate target keys:", targets["KEY"].duplicated().sum())
print("Missing sarcasm labels:", targets["Sarcasm"].isna().sum())

# Save clean target dataset
output = Path("MUStARD_Plus_Plus/processed")
output.mkdir(exist_ok=True)

targets.to_csv(
    output / "mustardpp_targets.csv",
    index=False
)

print("\nClean target dataset saved!")
print(output / "mustardpp_targets.csv")

