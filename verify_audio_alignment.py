import pandas as pd
import numpy as np

# Load text dataset
df = pd.read_csv("processed/verified_multimodal.csv")

# Load audio dataset
audio = np.load(
    "processed/verified_multimodal_audio.npz",
    allow_pickle=True
)

print("\n========== AUDIO ALIGNMENT CHECK ==========")

print("CSV samples:", len(df))

for key in audio.files:
    print(key, audio[key].shape)

# Check sample counts
assert len(df) == len(audio["labels"])
assert len(df) == len(audio["audio_stats"])
assert len(df) == len(audio["audio_sequences"])
assert len(df) == len(audio["audio_lengths"])

# Check IDs match in exactly the same order
csv_ids = df["id"].astype(str).to_numpy()
audio_ids = audio["ids"].astype(str)

assert np.array_equal(csv_ids, audio_ids), \
    "Sample IDs do not match!"

# Check labels
assert np.array_equal(
    df["sarcasm"].to_numpy(),
    audio["labels"]
), "Labels do not match!"

# Check audio values
assert np.isfinite(audio["audio_stats"]).all()
assert np.isfinite(audio["audio_sequences"]).all()

# Check lengths
assert np.all(audio["audio_lengths"] > 0)
assert np.all(audio["audio_lengths"] <= 18)

print("\nSample counts match.")
print("Sample IDs match in the same order.")
print("Labels match in the same order.")
print("Audio features contain valid values.")
print("Audio sequence lengths are valid.")

print("\n========== ALIGNMENT VERIFIED ==========")



