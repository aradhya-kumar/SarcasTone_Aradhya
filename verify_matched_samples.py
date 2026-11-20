import pandas as pd
import json
import re

pp = pd.read_csv("MUStARD_Plus_Plus/mustard++_text.csv")

with open("MUStARD/data/sarcasm_data.json", "r") as f:
    original = json.load(f)

targets = pp[pp["Sarcasm"].notna()].copy()

def normalize(text):
    return re.sub(r"\s+", " ", str(text)).strip().lower()

matched = []
text_mismatches = []
label_mismatches = []

for _, row in targets.iterrows():

    scene_id = str(row["SCENE"])

    if scene_id not in original:
        continue

    original_sample = original[scene_id]

    original_text = normalize(original_sample["utterance"])
    pp_text = normalize(row["SENTENCE"])

    original_label = int(original_sample["sarcasm"])
    pp_label = int(row["Sarcasm"])

    if original_text != pp_text:
        text_mismatches.append(scene_id)

    if original_label != pp_label:
        label_mismatches.append(scene_id)

    if original_text == pp_text and original_label == pp_label:
        matched.append(scene_id)

print("\n========== FINAL MATCH VERIFICATION ==========")
print("Correct text and label matches:", len(matched))
print("Text mismatches:", len(text_mismatches))
print("Label mismatches:", len(label_mismatches))

print("\nText mismatch IDs:", text_mismatches[:20])
print("Label mismatch IDs:", label_mismatches[:20])

print("\n========== COMPLETE ==========")
