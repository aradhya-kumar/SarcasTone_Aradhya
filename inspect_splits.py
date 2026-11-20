
import pickle

path = "MUStARD/data/split_indices.p"

with open(path, "rb") as f:
    splits = pickle.load(f, encoding="latin1")

print("\n========== ORIGINAL DATASET SPLITS ==========")

print("Object type:", type(splits))

if isinstance(splits, dict):

    for key, value in splits.items():
        print("\nSplit:", key)
        print("Type:", type(value))

        try:
            print("Length:", len(value))
            print("First 10 values:", list(value)[:10])
        except TypeError:
            print("Value:", value)

elif isinstance(splits, (list, tuple)):

    print("Number of split groups:", len(splits))

    for i, split in enumerate(splits):
        print(f"\nGroup {i}:")
        print("Type:", type(split))

        try:
            print("Length:", len(split))
            print("First 10 values:", list(split)[:10])
        except TypeError:
            print("Value:", split)

else:
    print("Content:", splits)

print("\n========== INSPECTION COMPLETE ==========")

