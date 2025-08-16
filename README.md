# Hey Chitti — Wake Word + Voice Command (MFCC + Whisper)

A tiny voice assistant that runs locally. It listens for the wake word **“hey chitti”** and, on detection, beeps, records your command, and transcribes it to text with Whisper.

- **Code layout:** see `src/` scripts below
- **Data:** place WAV files under `data/positive` and `data/negative`
- **Models:** saved into `models/` (`scaler.pkl`, `model.pkl`)

---

## 0) System Setup

### Dependencies
- **Python 3.9+**
- **System tools**
  - Ubuntu/Debian:
    ```bash
    sudo apt update
    sudo apt install -y python3-venv portaudio19-dev ffmpeg build-essential git
    ```
  - macOS (Homebrew):
    ```bash
    brew install portaudio ffmpeg git
    ```
  - Windows: install FFmpeg; `sounddevice` provides PortAudio via wheels.

### Create a virtual environment
```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows (PowerShell)
# .venv\Scripts\Activate.ps1
```

### Install Python packages
```bash
pip install -U pip
pip install numpy scipy librosa scikit-learn sounddevice matplotlib pandas joblib
# (or) pip install -r requirements.txt
```

---

## 1) Project Structure
```
.
├─ data/
│  ├─ positive/          # “hey chitti” clips (1.0–1.2 s)
│  └─ negative/          # other speech/noise/silence
├─ models/               # scaler.pkl, model.pkl
├─ src/
│  ├─ utils/
│  │  └─ audio.py        # MFCC feature helpers
│  ├─ record_samples.py  # record dataset (manual / countdown / VAD)
│  ├─ extract_features.py# WAV → features.csv
│  ├─ train.py           # logistic regression trainer
│  ├─ command_capture.py # VAD capture (used by detector)
│  └─ detect_rt.py       # realtime detector → capture → STT (Whisper)
└─ README.md
```

---

## 2) Record Audio

List microphones to find your device index:
```bash
python src/record_samples.py --list-devices
```

### Record positives (say “hey chitti”)
```bash
python src/record_samples.py --label positive --count 40 --device <IDX> --start manual --seconds 1.2
python src/record_samples.py --label positive --count 40 --device <IDX> --start auto --countdown 3 --seconds 1.2
python src/record_samples.py --label positive --count 40 --device <IDX> --start vad --seconds 1.2 --prepad 0.2
```

### Record negatives (other speech/noise)
```bash
python src/record_samples.py --label negative --count 80 --device <IDX> --start auto --countdown 2 --seconds 1.2
```

**All `record_samples.py` options**
```
--label {positive,negative}    (required) which folder to save to
--count INT                    number of clips to record (default: 50)
--sr INT                       sample rate (default: 16000)
--seconds FLOAT                clip length in seconds (default: 1.0)
--channels INT                 channels (default: 1)
--device STR|INT               input device index or name substring
--list-devices                 list input devices and exit
--start {auto,manual,vad}      start mode (default: auto)
--countdown INT                countdown seconds for auto mode (default: 2)
--vad-thresh FLOAT             VAD start threshold (RMS) (default: 0.01)
--vad-timeout FLOAT            VAD wait timeout seconds (default: 8.0)
--prepad FLOAT                 seconds kept before VAD trigger (default: 0.2)
--gap FLOAT                    pause between takes (default: 0.4)
```

Tips: Speak at normal volume, mic ~10–20 cm away, slightly off-axis. Mix rooms/backgrounds to improve robustness.

---

## 3) Extract Features (MFCC)

```bash
python src/extract_features.py
# → features.csv
```
- Uses 16 kHz audio, 13 MFCCs + deltas, 40 mel bands, `n_fft=512`, `hop_length=160`.
- Normalizes RMS before feature extraction.

---

## 4) Train the Wake Word Model

```bash
python src/train.py
# Saves models/scaler.pkl and models/model.pkl
```
- Logistic Regression with `class_weight="balanced"`.
- Prints validation metrics to console.

---

## 5) Install Whisper (for STT)

We use **whisper.cpp** (offline, local).

```bash
git clone https://github.com/ggerganov/whisper.cpp
cd whisper.cpp && make -j
# English-only:
./models/download-ggml-model.sh base.en
# Multilingual (Tamil + English, better accuracy for Tamil):
./models/download-ggml-model.sh small
# (optional larger: medium, large-v3)
```

Smoke test:
```bash
./build/bin/whisper-cli -m ./models/ggml-base.en.bin -f ./samples/jfk.wav -l en
```

---

## 6) Run the Real-Time Detector

### English example
```bash
python src/detect_rt.py   --device <IDX>   --threshold 0.6 --consec 2   --window 1.0 --hop 0.25   --cooldown 1.5   --cmd-start-timeout 4.0   --whisper-bin "<PATH_TO>/whisper.cpp/build/bin/whisper-cli"   --whisper-model "<PATH_TO>/whisper.cpp/models/ggml-base.en.bin"   --lang en
```

### Tamil example (multilingual model)
```bash
python src/detect_rt.py   --device <IDX>   --threshold 0.6 --consec 2   --window 1.0 --hop 0.25   --cooldown 1.5   --cmd-start-timeout 4.0   --whisper-bin "<PATH_TO>/whisper.cpp/build/bin/whisper-cli"   --whisper-model "<PATH_TO>/whisper.cpp/models/ggml-small.bin"   --lang ta
```

### With a custom prompt (bias terms/names)
```bash
python src/detect_rt.py ... --prompt "Kavin, Chennai, AC, lights, turn on, turn off"
```

**All `detect_rt.py` options**
```
--sr INT                       sample rate (default: 16000)
--window FLOAT                 analysis window seconds (default: 1.0)
--hop FLOAT                    stride between windows seconds (default: 0.25)
--threshold FLOAT              wake probability threshold (default: 0.6)
--consec INT                   consecutive windows above threshold to trigger (default: 2)
--device STR|INT               input device index or name substring
--cooldown FLOAT               seconds to flush/ignore after command (default: 1.5)

# Command capture (VAD-based endpointing)
--cmd-max-seconds FLOAT        max command length (default: 6.0)
--cmd-prepad FLOAT             pre-roll seconds kept before voice start (default: 0.3)
--cmd-start-thresh FLOAT       VAD start RMS threshold (default: 0.01)
--cmd-silence-thresh FLOAT     VAD silence RMS threshold (default: 0.006)
--cmd-silence-duration FLOAT   end when silence lasts this long (default: 0.7)
--cmd-start-timeout FLOAT      cancel if no speech starts within this time (default: 4.0)

# Speech-to-text (Whisper)
--whisper-bin PATH             path to whisper.cpp binary (whisper-cli or main)
--whisper-model PATH           path to ggml model file
--lang STR                     language code (e.g., en, ta). Required for best results.
--prompt STR                   initial prompt to bias decoding (optional)

# (Optional) Vosk fallback (if integrated in your version)
--vosk-model-dir PATH          path to Vosk model directory (en only suggested)
```

**What the flags mean (quick):**
- `window`/`hop`: how we slice the mic stream (overlapping windows). Smaller `hop` = faster reaction.
- `threshold` + `consec`: how strict the wake trigger is.
- `cooldown`: after a detection, we flush old audio so it doesn’t re-trigger immediately.
- `cmd-*`: how we capture your command (start on voice, stop on silence).
- `whisper-*`, `lang`, `prompt`: speech-to-text controls.

---

## 7) Optional: Vosk (offline fallback)

Install:
```bash
pip install vosk
mkdir -p ~/models && cd ~/models
wget https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
unzip -q vosk-model-small-en-us-0.15.zip
```

Run with fallback (if your `detect_rt.py` version supports it):
```bash
python src/detect_rt.py --device <IDX> --vosk-model-dir ~/models/vosk-model-small-en-us-0.15
```

---

## 8) Common Workflows

**Quick start (fresh project):**
```bash
# 1) Record dataset (use your device index)
python src/record_samples.py --label positive --count 40 --device <IDX> --start auto --countdown 3 --seconds 1.2
python src/record_samples.py --label negative --count 80 --device <IDX> --start auto --countdown 2 --seconds 1.2

# 2) Build features + train
python src/extract_features.py
python src/train.py

# 3) Run detector (English)
python src/detect_rt.py --device <IDX> --threshold 0.6 --consec 2 --window 1.0 --hop 0.25 --cooldown 1.5   --cmd-start-timeout 4.0   --whisper-bin "<PATH_TO>/whisper.cpp/build/bin/whisper-cli"   --whisper-model "<PATH_TO>/whisper.cpp/models/ggml-base.en.bin"   --lang en
```

---

## Troubleshooting

- **No mic input / recording silent** → choose correct `--device` after `--list-devices`.
- **“Empty filters detected in mel frequency basis”** → MFCC uses `n_mels=40`, `n_fft=512` in `utils/audio.py`.
- **Immediate re-trigger after command** → ensure `--cooldown` is set (1.5–2.0) and the code flushes the stream.
- **Cuts first word** → increase `--cmd-prepad` to 0.4.
- **Whisper prints nothing** → without `-otxt -of`, it prints to console; or read the generated `.txt` file.
- **Tamil transcription poor** → use a **bigger multilingual model** (`small`→`medium`→`large-v3`) and a quiet room.

---

## License

Code is released under the MIT License. See [LICENSE](./LICENSE) for details.

