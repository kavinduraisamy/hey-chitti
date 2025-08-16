# utils/audio.py
import numpy as np
import librosa

def load_audio_mono(path, sr=16000, duration=1.0):
    y, sr = librosa.load(path, sr=sr, mono=True)
    target_len = int(sr * duration)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode="constant")
    else:
        y = y[:target_len]
    return y, sr

def extract_feature_vector(y, sr=16000, n_mfcc=13, n_mels=40):
    # ~32 ms window, 10 ms hop
    n_fft = 512
    hop_length = 160

    mfcc = librosa.feature.mfcc(
        y=y, sr=sr,
        n_mfcc=n_mfcc,
        n_mels=n_mels,         # <= fewer mel bands avoids empty filters
        n_fft=n_fft,
        hop_length=hop_length,
        fmin=20, fmax=4000
    )
    delta = librosa.feature.delta(mfcc)

    mfcc_mean = mfcc.mean(axis=1)
    mfcc_std  = mfcc.std(axis=1) + 1e-8
    dlt_mean  = delta.mean(axis=1)
    dlt_std   = delta.std(axis=1) + 1e-8

    zcr = librosa.feature.zero_crossing_rate(
        y, frame_length=n_fft, hop_length=hop_length
    )
    zcr_mean = zcr.mean(); zcr_std = zcr.std() + 1e-8

    spec_cent = librosa.feature.spectral_centroid(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length
    )
    sc_mean = spec_cent.mean(); sc_std = spec_cent.std() + 1e-8

    return np.concatenate([
        mfcc_mean, mfcc_std, dlt_mean, dlt_std,
        [zcr_mean, zcr_std, sc_mean, sc_std]
    ])

