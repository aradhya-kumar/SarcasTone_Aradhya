import pandas as pd
import json

# Load MUStARD++
pp = pd.read_csv("MUStARD_Plus_Plus/mustard++_text.csv")

# Load original MUStARD
with open("MUStARD/data/sarcasm_data.json", "r") as f:
    original = json.load(f)

# Select ALL labelled rows, not just rows ending in _u
targets = pp[pp["Sarcasm"].notna()].copy()

# Compare original IDs with MUStARD++ SCENE values
original_ids = set(original.keys())
pp_scene_ids = set(targets["SCENE"].astype(str))

matching_ids = original_ids & pp_scene_ids
original_missing = original_ids - pp_scene_ids
pp_new = pp_scene_ids - original_ids

print("\n========== ID MATCHING REPORT ==========")

print("Original MUStARD IDs:", len(original_ids))
print("MUStARD++ labelled rows:", len(targets))
print("Unique MUStARD++ scenes:", len(pp_scene_ids))

print("\nMatching scene IDs:", len(matching_ids))
print("Original IDs not found in MUStARD++:", len(original_missing))
print("MUStARD++ scenes not found in original:", len(pp_new))

print("\nSample matching IDs:")
print(list(matching_ids)[:10])

print("\nSample original IDs not found:")
print(list(original_missing)[:10])

print("\nSample MUStARD++ scenes not found:")
print(list(pp_new)[:10])

print("\n========== END REPORT ==========")
