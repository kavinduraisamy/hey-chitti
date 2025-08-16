import argparse, os
import numpy as np, sounddevice as sd
from joblib import load
from utils.audio import extract_feature_vector
BASE = os.path.join(os.path.dirname(__file__), "..")
MODEL_DIR = os.path.join(BASE, "models")

def record_block(seconds=1.0, sr=16000):
    frames = int(sr * seconds)
    a = sd.rec(frames, samplerate=sr, channels=1, dtype="float32"); sd.wait(); return a[:,0]

ap = argparse.ArgumentParser(); ap.add_argument("--sr", type=int, default=16000)
ap.add_argument("--seconds", type=float, default=1.0); ap.add_argument("--threshold", type=float, default=0.6)
ap.add_argument("--consec", type=int, default=3); args = ap.parse_args()
scaler = load(os.path.join(MODEL_DIR, "scaler.pkl")); model = load(os.path.join(MODEL_DIR, "model.pkl"))
print("Listening... Ctrl+C to stop."); hot=0
while True:
    y = record_block(args.seconds, args.sr)
    x = extract_feature_vector(y, args.sr).astype(np.float32).reshape(1,-1)
    x = scaler.transform(x); p=float(model.predict_proba(x)[0,1]); print(f"p(wake)={p:.3f}")
    hot = hot+1 if p>=args.threshold else 0
    if hot>=args.consec: print("🔔 Wake word detected!"); hot=0
