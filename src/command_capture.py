#!/usr/bin/env python3
# Command capture with VAD start + end, pre-roll, RMS normalization, and START TIMEOUT
import time, sys, collections
from typing import Optional
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write as wavwrite

def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2)) + 1e-12)

def normalize_to_rms(y: np.ndarray, target: float = 0.05, max_gain: float = 10.0) -> np.ndarray:
    r = _rms(y)
    g = min(max_gain, target / r)
    return np.clip(y * g, -1.0, 1.0)

def _resolve_device(device_arg):
    if device_arg is None: return None
    try:
        return int(device_arg)
    except ValueError:
        want = device_arg.lower()
        for i, d in enumerate(sd.query_devices()):
            if d.get("max_input_channels",0)>0 and want in d["name"].lower():
                return i
        raise ValueError(f"No input device matching {device_arg!r}")

def capture_command(
    sr: int = 16000,
    device=None,
    channels: int = 1,
    prepad: float = 0.3,
    start_thresh: float = 0.01,        # VAD start threshold (RMS)
    silence_thresh: float = 0.006,     # VAD end threshold (RMS)
    silence_duration: float = 0.7,     # end when silence lasts this long
    max_seconds: float = 6.0,          # hard cap on utterance length
    start_timeout: float = 4.0,        # ⬅️ NEW: if no speech starts in this many seconds, raise TimeoutError
    normalize_target: float = 0.05,
    save_path: Optional[str] = None
) -> np.ndarray:
    """
    Returns: mono float32 waveform at `sr`. Raises TimeoutError if no speech starts before `start_timeout`.
    Optionally writes int16 WAV to `save_path`.
    """
    dev = _resolve_device(device)
    sd.check_input_settings(device=dev, channels=channels, samplerate=sr)

    hop = max(128, int(0.05 * sr))    # ~50 ms
    preN = int(prepad * sr)
    ring = collections.deque(maxlen=preN)   # pre-roll
    chunks = []                                # audio after trigger
    triggered = False
    t_begin = time.time()
    silence_run = 0.0

    with sd.InputStream(samplerate=sr, channels=channels, dtype="float32", device=dev, blocksize=0) as stream:
        while True:
            # timeout before trigger?
            if not triggered and start_timeout > 0 and (time.time() - t_begin) > start_timeout:
                raise TimeoutError("No speech detected before start timeout.")

            data, overflow = stream.read(hop)
            if overflow:
                print("⚠️ input overflow", file=sys.stderr)
            mono = data.mean(axis=1) if channels > 1 else data[:,0]

            if not triggered:
                ring.extend(mono)
                if _rms(mono) >= start_thresh:
                    chunks.append(np.array(ring, dtype=np.float32))
                    chunks.append(mono)
                    triggered = True
                    silence_run = 0.0
            else:
                chunks.append(mono)
                # end-of-speech detection
                if _rms(mono) < silence_thresh:
                    silence_run += hop / sr
                else:
                    silence_run = 0.0

                dur = sum(len(c) for c in chunks) / sr
                if silence_run >= silence_duration or dur >= max_seconds:
                    break

    y = np.concatenate(chunks, axis=0) if chunks else np.zeros(int(sr*1.0), dtype=np.float32)
    # exact length cap if needed
    Nmax = int(sr * max_seconds)
    if len(y) > Nmax:
        y = y[:Nmax]

    # normalize
    y = normalize_to_rms(y, target=normalize_target)

    if save_path:
        wavwrite(save_path, sr, (np.clip(y, -1, 1) * 32767).astype(np.int16))
    return y

