
import pandas as pd
import json
import re

pp = pd.read_csv("MUStARD_Plus_Plus/mustard++_text.csv")

with open("MUStARD/data/sarcasm_data.json", "r") as f:
    original = json.load(f)

# Identify all rows carrying a sarcasm label
labelled = pp[pp["Sarcasm"].notna()].copy()

# Identify target rows using the current rule
targets = pp[pp["KEY"].astype(str).str.endswith("_u")].copy()

print("\n========== DIAGNOSTIC REPORT ==========")

print("\n1. Labelled rows:", len(labelled))
print("2. Target rows ending in _u:", len(targets))

print("\n3. Labelled rows NOT ending in _u:")
print(
    labelled[
        ~labelled["KEY"].astype(str).str.endswith("_u")
    ][["SCENE", "KEY", "SENTENCE", "Sarcasm"]].to_string(index=False)
)

print("\n4. Target rows with missing labels:")
print(
    targets[targets["Sarcasm"].isna()][["SCENE", "KEY", "SENTENCE"]]
)

print("\n5. Duplicate target keys:")
print(targets[targets["KEY"].duplicated(keep=False)][
    ["SCENE", "KEY", "SENTENCE"]
].to_string(index=False))

# Compare normalized text using record counts, not sets
def normalize(text):
    return re.sub(r"\s+", " ", str(text)).strip().lower()

original_records = [
    (normalize(item["utterance"]), int(item["sarcasm"]))
    for item in original.values()
]

pp_records = [
    (normalize(row["SENTENCE"]), int(row["Sarcasm"]))
    for _, row in targets.iterrows()
]

from collections import Counter

original_counts = Counter(original_records)
pp_counts = Counter(pp_records)

matched = sum(
    min(count, pp_counts[record])
    for record, count in original_counts.items()
)

print("\n6. Original records:", len(original_records))
print("7. Original unique text-label pairs:", len(original_counts))
print("8. Repeated original text-label pairs:",
      len(original_records) - len(original_counts))
print("9. Multiset text-label matches:", matched)
print("10. Original records unmatched by text and label:",
      len(original_records) - matched)

print("\n11. Target keys with unexpected suffixes:")
print(
    targets[
        ~targets["KEY"].astype(str).str.endswith("_u")
    ]["KEY"].tolist()
)

print("\n========== END REPORT ==========")

