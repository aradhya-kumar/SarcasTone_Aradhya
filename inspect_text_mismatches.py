import pandas as pd
import json

pp = pd.read_csv("MUStARD_Plus_Plus/mustard++_text.csv")

with open("MUStARD/data/sarcasm_data.json", "r") as f:
    original = json.load(f)

mismatch_ids = [
    "1_5617",
    "1_7089",
    "1_8746",
    "2_235",
    "2_24",
    "2_380"
]

print("\n========== TEXT MISMATCH DETAILS ==========")

for sample_id in mismatch_ids:

    original_sample = original[sample_id]

    pp_sample = pp[
        (pp["SCENE"].astype(str) == sample_id) &
        (pp["Sarcasm"].notna())
    ]

    print("\n" + "=" * 65)
    print("SAMPLE ID:", sample_id)

    print("\nORIGINAL MUStARD TEXT:")
    print(original_sample["utterance"])

    print("\nMUStARD++ TEXT:")

    if len(pp_sample) > 0:
        print(pp_sample.iloc[0]["SENTENCE"])
    else:
        print("Not found")

    print("\nORIGINAL LABEL:", original_sample["sarcasm"])

    if len(pp_sample) > 0:
        print("MUStARD++ LABEL:", pp_sample.iloc[0]["Sarcasm"])

print("\n========== INSPECTION COMPLETE ==========")
