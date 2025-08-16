#!/usr/bin/env python3
import argparse, os, time, collections, tempfile, subprocess
import numpy as np, sounddevice as sd
from joblib import load
try:
    from utils.audio import extract_feature_vector, normalize_to_rms
except Exception:
    from utils.audio import extract_feature_vector
    def normalize_to_rms(y, target=0.05, max_gain=10.0):
        rms = float(np.sqrt(np.mean(y**2)) + 1e-12)
        return np.clip(y * min(max_gain, target / rms), -1.0, 1.0)

from command_capture import capture_command

BASE = os.path.join(os.path.dirname(__file__), "..")
MODEL_DIR = os.path.join(BASE, "models")

def resolve_device(device_arg):
    if device_arg is None: return None
    try: return int(device_arg)
    except ValueError:
        want = device_arg.lower()
        for i, d in enumerate(sd.query_devices()):
            if d.get("max_input_channels",0)>0 and want in d["name"].lower():
                return i
        raise ValueError(f"No input device matching {device_arg!r}")

def beep(freq=1000.0, ms=200, sr=16000, device=None):
    t = np.linspace(0, ms/1000.0, int(sr*ms/1000.0), endpoint=False)
    y = (0.08*np.sin(2*np.pi*freq*t)).astype(np.float32)
    sd.play(y, samplerate=sr, device=device); sd.wait()

def transcribe_with_whisper_cpp(wav_path, whisper_bin, whisper_model, lang="en", prompt=None):
    whisper_bin   = os.path.expanduser(whisper_bin) if whisper_bin else None
    whisper_model = os.path.expanduser(whisper_model) if whisper_model else None
    if not whisper_bin or not os.path.exists(whisper_bin): return None, "whisper.cpp binary not found"
    if not whisper_model or not os.path.exists(whisper_model): return None, "whisper.cpp model not found"
    # prefer whisper-cli if next to 'main'
    bin_dir = os.path.dirname(whisper_bin)
    cli = os.path.join(bin_dir, "whisper-cli")
    if os.path.basename(whisper_bin) == "main" and os.path.exists(cli):
        whisper_bin = cli

    out_prefix = os.path.join(tempfile.gettempdir(), "cmd_out")
    cmd = [whisper_bin, "-m", whisper_model, "-f", wav_path, "-l", lang, "-otxt", "-of", out_prefix, "-np"]
    if prompt:
        cmd += ["--prompt", prompt]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with open(out_prefix + ".txt", "r", encoding="utf-8") as f:
            return f.read().strip(), None
    except Exception as e:
        return None, f"whisper.cpp failed: {e}"

def simple_intent(text: str):
    t = (text or "").lower()
    if not t: return ("NONE", {})
    if "light" in t and ("on" in t or "turn on" in t): return ("LIGHT_ON", {})
    if "light" in t and ("off" in t or "turn off" in t): return ("LIGHT_OFF", {})
    import re
    m = re.search(r"(set|change).*ac.*(\d{2})", t)
    if m: return ("SET_AC_TEMP", {"temp": int(m.group(2))})
    if "time" in t: return ("TELL_TIME", {})
    return ("RAW_TEXT", {"text": t})

def main():
    ap = argparse.ArgumentParser()
    # wake-word detector
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--window", type=float, default=1.0)
    ap.add_argument("--hop", type=float, default=0.25)
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--consec", type=int, default=2)
    ap.add_argument("--device", type=str, default=None)
    # cooldown after command to avoid re-trigger
    ap.add_argument("--cooldown", type=float, default=1.5)
    # command capture
    ap.add_argument("--cmd-max-seconds", type=float, default=6.0)
    ap.add_argument("--cmd-prepad", type=float, default=0.3)
    ap.add_argument("--cmd-start-thresh", type=float, default=0.01)
    ap.add_argument("--cmd-silence-thresh", type=float, default=0.006)
    ap.add_argument("--cmd-silence-duration", type=float, default=0.7)
    ap.add_argument("--cmd-start-timeout", type=float, default=4.0,  # ⬅️ NEW
                    help="If no speech starts within this many seconds, cancel and return to wake word")
    # STT
    ap.add_argument("--whisper-bin", type=str, default=None)
    ap.add_argument("--whisper-model", type=str, default=None)
    ap.add_argument("--lang", type=str, default="en")
    ap.add_argument("--prompt", type=str, default=None)
    args = ap.parse_args()

    dev = resolve_device(args.device)
    N_win = int(args.window * args.sr)
    N_hop = int(args.hop * args.sr)

    scaler = load(os.path.join(MODEL_DIR, "scaler.pkl"))
    model  = load(os.path.join(MODEL_DIR, "model.pkl"))

    ring = collections.deque(maxlen=N_win)
    sd.check_input_settings(device=dev, channels=1, samplerate=args.sr)
    print(f"Listening (device={dev if dev is not None else 'default'} @ {args.sr} Hz) "
          f"[win={args.window:.2f}s hop={args.hop:.2f}s thr={args.threshold} consec={args.consec}]")

    hits = 0
    with sd.InputStream(samplerate=args.sr, channels=1, dtype="float32", device=dev, blocksize=0) as stream:
        # prime window
        while len(ring) < N_win:
            data, _ = stream.read(min(1024, N_win - len(ring)))
            ring.extend(data[:,0])

        while True:
            # evaluate current window
            y = np.array(ring, dtype=np.float32)
            y = normalize_to_rms(y, target=0.05)
            x = extract_feature_vector(y, args.sr).astype(np.float32).reshape(1,-1)
            x = scaler.transform(x)
            p = float(model.predict_proba(x)[0,1])
            print(f"p(wake)={p:.3f}")

            hits = hits + 1 if p >= args.threshold else 0
            if hits >= args.consec:
                print("🔔 Wake word detected!")
                hits = 0
                try:
                    beep(device=dev)
                except Exception:
                    pass

                # ---- CAPTURE with start-timeout ----
                tmp_wav = os.path.join(tempfile.gettempdir(), "cmd.wav")
                try:
                    cmd_audio = capture_command(
                        sr=args.sr, device=dev, channels=1,
                        prepad=args.cmd_prepad,
                        start_thresh=args.cmd_start_thresh,
                        silence_thresh=args.cmd_silence_thresh,
                        silence_duration=args.cmd_silence_duration,
                        max_seconds=args.cmd_max_seconds,
                        start_timeout=args.cmd_start_timeout,   # ⬅️ NEW
                        normalize_target=0.05,
                        save_path=tmp_wav
                    )
                except TimeoutError:
                    print("⏳ No speech detected. Returning to wake-word listening…")
                    # flush + re-prime so we don't re-trigger
                    discard = int(args.cooldown * args.sr)
                    while discard > 0:
                        n = min(4096, discard)
                        try:
                            stream.read(n)
                        except Exception:
                            break
                        discard -= n
                    ring.clear()
                    while len(ring) < N_win:
                        data, _ = stream.read(min(1024, N_win - len(ring)))
                        ring.extend(data[:,0])
                    continue  # back to listening

                print(f"🎙️  Captured command ({len(cmd_audio)/args.sr:.2f}s) -> {tmp_wav}")

                # ---- TRANSCRIBE ----
                text, err = transcribe_with_whisper_cpp(tmp_wav, args.whisper_bin, args.whisper_model, lang=args.lang, prompt=args.prompt)
                if text is None:
                    print(f"❌ STT error: {err}")
                else:
                    print(f"📝 Transcript: {text}")
                    intent, params = simple_intent(text)
                    print(f"➡️  Intent: {intent}  Params: {params}")

                # ---- COOL DOWN & RE-PRIME ----
                discard = int(args.cooldown * args.sr)
                while discard > 0:
                    n = min(4096, discard)
                    try:
                        stream.read(n)
                    except Exception:
                        break
                    discard -= n
                ring.clear()
                while len(ring) < N_win:
                    data, _ = stream.read(min(1024, N_win - len(ring)))
                    ring.extend(data[:,0])
                continue

            # advance by hop
            need = N_hop
            while need > 0:
                n = min(1024, need)
                data, overflow = stream.read(n)
                if overflow:
                    print("⚠️ input overflow")
                ring.extend(data[:,0])
                need -= n

if __name__ == "__main__":
    main()

