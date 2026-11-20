import json
import pickle
import pandas as pd

# Load original MUStARD annotations
with open("MUStARD/data/sarcasm_data.json", "r") as f:
    original = json.load(f)

# Load MUStARD++ data
pp = pd.read_csv("MUStARD_Plus_Plus/mustard++_text.csv")

# Load original audio features
with open("MUStARD/data/audio_features.p", "rb") as f:
    audio = pickle.load(f, encoding="latin1")

missing_ids = ["2_99", "2_167"]

print("\n========== MISSING ID INVESTIGATION ==========")

for sample_id in missing_ids:

    print(f"\nSample ID: {sample_id}")

    if sample_id in original:
        sample = original[sample_id]

        print("Original text:", sample["utterance"])
        print("Sarcasm label:", sample["sarcasm"])

    else:
        print("Not found in original annotations")

    if sample_id in audio:
        print("Audio features: AVAILABLE")
        print("Audio shape:", audio[sample_id].shape)
    else:
        print("Audio features: NOT FOUND")

    match = pp[pp["SCENE"].astype(str) == sample_id]

    if len(match) > 0:
        print("MUStARD++ scene: FOUND")
        print(match[["SCENE", "KEY", "SENTENCE", "Sarcasm"]].to_string(index=False))
    else:
        print("MUStARD++ scene: NOT FOUND")

print("\n========== INVESTIGATION COMPLETE ==========")
