import pandas as pd
import json

pp = pd.read_csv("MUStARD_Plus_Plus/mustard++_text.csv")

with open("MUStARD/data/sarcasm_data.json", "r") as f:
    original = json.load(f)

sample_ids = [
    "1_5617",
    "1_7089",
    "1_8746",
    "2_235",
    "2_24",
    "2_380"
]

for sample_id in sample_ids:

    print("\n" + "=" * 75)
    print("ORIGINAL ID:", sample_id)

    print("\nORIGINAL MUStARD:")
    print("Text:", original[sample_id]["utterance"])
    print("Label:", original[sample_id]["sarcasm"])

    print("\nALL MUStARD++ ROWS FOR THIS SCENE:")

    rows = pp[pp["SCENE"].astype(str) == sample_id]

    if len(rows) == 0:
        print("No rows found")
    else:
        print(
            rows[["SCENE", "KEY", "SENTENCE", "Sarcasm"]]
            .to_string(index=False)
        )

print("\n" + "=" * 75)
