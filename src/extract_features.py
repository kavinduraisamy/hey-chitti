import os, glob
import pandas as pd
from utils.audio import load_audio_mono, extract_feature_vector
BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "features.csv")
rows = []
for label in ["positive","negative"]:
    for fp in glob.glob(os.path.join(DATA, label, "*.wav")):
        y, sr = load_audio_mono(fp, 16000, 1.0)
        feats = extract_feature_vector(y, sr)
        rows.append(list(feats) + [label, os.path.basename(fp)])
cols = [
    *[f"mfcc_mean_{i}" for i in range(13)],
    *[f"mfcc_std_{i}" for i in range(13)],
    *[f"delta_mean_{i}" for i in range(13)],
    *[f"delta_std_{i}" for i in range(13)],
    "zcr_mean","zcr_std","speccent_mean","speccent_std","label","filename"
]
if rows:
    pd.DataFrame(rows, columns=cols).to_csv(OUT, index=False)
    print(f"Wrote {OUT} with {len(rows)} rows")
else:
    print("No WAVs found. Put files under data/positive and data/negative.")
