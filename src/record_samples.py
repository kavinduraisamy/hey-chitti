#!/usr/bin/env python3
# Mic recorder with manual start, countdown, and VAD trigger
import argparse, os, time, sys, collections
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write as wavwrite

# ---------- Utilities ----------
def list_devices():
    print("\n=== Input Devices ===")
    for idx, dev in enumerate(sd.query_devices()):
        if dev.get("max_input_channels", 0) > 0:
            print(f"[{idx}] {dev['name']}  | max_in_ch={dev['max_input_channels']}  sr_hint={dev.get('default_samplerate')}")
    print()

def resolve_device(device_arg):
    """Return device index or None. Accepts index or substring name."""
    if device_arg is None:
        return None
    try:
        return int(device_arg)  # allow numeric index
    except ValueError:
        want = device_arg.lower()
        for i, d in enumerate(sd.query_devices()):
            if d.get("max_input_channels", 0) > 0 and want in d["name"].lower():
                return i
        raise ValueError(f"No input device matching {device_arg!r}")

def save_wav(path, sr, audio_f32):
    """Save float32 mono [-1,1] as int16 WAV."""
    audio_i16 = np.clip(audio_f32, -1.0, 1.0)
    audio_i16 = (audio_i16 * 32767.0).astype(np.int16)
    wavwrite(path, sr, audio_i16)

def rms(y):  # simple level meter
    return float(np.sqrt(np.mean(y**2)) + 1e-12)

# ---------- Recording primitives ----------
def record_exact(seconds=1.0, sr=16000, device=None, channels=1):
    """Record exactly <seconds> into a mono array using InputStream."""
    frames_total = int(sr * seconds)
    buf = np.zeros((frames_total, channels), dtype=np.float32)
    got = 0
    sd.check_input_settings(device=device, channels=channels, samplerate=sr)
    with sd.InputStream(samplerate=sr, channels=channels, dtype="float32",
                        device=device, blocksize=0) as stream:
        while got < frames_total:
            to_read = min(1024, frames_total - got)
            data, overflow = stream.read(to_read)
            if overflow:
                print("⚠️  Input overflow (close other audio apps).", file=sys.stderr)
            n = len(data)
            buf[got:got+n, :] = data
            got += n
    mono = buf.mean(axis=1) if channels > 1 else buf[:, 0]
    return mono

def record_vad(seconds=1.0, sr=16000, device=None, channels=1,
               vad_thresh=0.01, timeout=8.0, prepad=0.2):
    """
    Wait until RMS exceeds vad_thresh (within <timeout>), then capture <seconds>.
    Keeps <prepad> seconds of audio from *before* trigger (ring buffer).
    """
    sd.check_input_settings(device=device, channels=channels, samplerate=sr)
    hop = max(128, int(0.05 * sr))   # ~50ms hop
    preN = int(prepad * sr)
    ring = collections.deque(maxlen=preN)  # store mono samples
    captured = []
    triggered = False
    t0 = time.time()

    with sd.InputStream(samplerate=sr, channels=channels, dtype="float32",
                        device=device, blocksize=0) as stream:
        while True:
            # timeout before trigger?
            if not triggered and (time.time() - t0) > timeout:
                raise TimeoutError("VAD timeout: no voice detected.")

            data, overflow = stream.read(hop)
            if overflow:
                print("⚠️  Input overflow.", file=sys.stderr)

            mono = data.mean(axis=1) if channels > 1 else data[:, 0]

            if not triggered:
                ring.extend(mono)  # keep pre-roll
                if rms(mono) >= vad_thresh:
                    pre = np.array(ring, dtype=np.float32)
                    captured.append(pre)
                    captured.append(mono)
                    triggered = True
                    t0 = time.time()  # reuse variable for post-capture timing if needed
            else:
                captured.append(mono)
                dur = sum(len(x) for x in captured) / sr
                if dur >= seconds:
                    break

    y = np.concatenate(captured, axis=0)
    # ensure exact length
    N = int(seconds * sr)
    if len(y) < N:
        y = np.pad(y, (0, N - len(y)))
    else:
        y = y[:N]
    return y

# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser(description="Record clips for wake-word dataset.")
    ap.add_argument("--label", choices=["positive", "negative"], required=True,
                    help="positive = wake word, negative = other/noise")
    ap.add_argument("--count", type=int, default=50)
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--seconds", type=float, default=1.0, help="clip length")
    ap.add_argument("--channels", type=int, default=1)
    ap.add_argument("--device", type=str, help="device index or name substring (use --list-devices)")
    ap.add_argument("--list-devices", action="store_true", help="print input devices and exit")

    ap.add_argument("--start", choices=["auto", "manual", "vad"], default="auto",
                    help="auto=countdown then record, manual=press Enter, vad=voice-activated")
    ap.add_argument("--countdown", type=int, default=2, help="seconds before recording in auto mode")
    ap.add_argument("--vad-thresh", type=float, default=0.01, help="RMS trigger for vad mode (try 0.005–0.02)")
    ap.add_argument("--vad-timeout", type=float, default=8.0, help="max seconds to wait for voice in vad mode")
    ap.add_argument("--prepad", type=float, default=0.2, help="seconds kept before VAD trigger")
    ap.add_argument("--gap", type=float, default=0.4, help="pause between clips")
    args = ap.parse_args()

    if args.list_devices:
        list_devices()
        sys.exit(0)

    # resolve device
    try:
        dev_index = resolve_device(args.device)
    except Exception as e:
        print(f"Device error: {e}", file=sys.stderr)
        list_devices()
        sys.exit(2)

    out_dir = os.path.join(os.path.dirname(__file__), "..", "data", args.label)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\nRecording {args.count} × {args.seconds:.2f}s {args.label} clips @ {args.sr} Hz, "
          f"device={dev_index if dev_index is not None else 'default'}, start={args.start}\n")

    n_captured = 0
    try:
        while n_captured < args.count:
            if args.start == "manual":
                input(f"[{n_captured+1}/{args.count}] Press Enter, then speak…")
                y = record_exact(args.seconds, args.sr, dev_index, args.channels)

            elif args.start == "auto":
                print(f"[{n_captured+1}/{args.count}] Get ready…", end=" ", flush=True)
                for t in range(args.countdown, 0, -1):
                    print(f"{t}", end=" ", flush=True); time.sleep(1)
                print("Go!")
                y = record_exact(args.seconds, args.sr, dev_index, args.channels)

            else:  # vad
                print(f"[{n_captured+1}/{args.count}] Say the word (listening up to {args.vad_timeout:.0f}s)…")
                try:
                    y = record_vad(args.seconds, args.sr, dev_index, args.channels,
                                   vad_thresh=args.vad_thresh, timeout=args.vad_timeout, prepad=args.prepad)
                except TimeoutError:
                    print("No voice detected. Retrying…")
                    continue  # don't increment n_captured; retry this index

            r, p = rms(y), float(np.max(np.abs(y)))
            ts = int(time.time() * 1000)
            path = os.path.join(out_dir, f"{args.label}_{ts}.wav")
            save_wav(path, args.sr, y)
            print(f"Saved {path}  (RMS={r:.5f}, Peak={p:.5f})")
            n_captured += 1
            time.sleep(args.gap)

    except KeyboardInterrupt:
        print("\nStopped by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error while recording: {e}", file=sys.stderr)
        sys.exit(2)

if __name__ == "__main__":
    main()

