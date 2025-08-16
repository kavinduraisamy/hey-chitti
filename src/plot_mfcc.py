# plot_mfcc.py
import argparse
import librosa, librosa.display
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--sr", type=int, default=16000)
    args = ap.parse_args()

    y, sr = librosa.load(args.wav, sr=args.sr, mono=True)
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr,
        n_mfcc=13,
        n_mels=40,     # <= fewer mel bands
        n_fft=512,
        hop_length=160,
        fmin=20, fmax=4000
    )
    plt.figure()
    librosa.display.specshow(mfcc, x_axis="time")
    plt.colorbar(); plt.title("MFCC (13) — 40 mel bands"); plt.tight_layout(); plt.show()

if __name__ == "__main__":
    main()

