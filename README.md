# 🛡️ DeepVoice Shield v2.0

> **Real-time AI Voice Deepfake Detector for Vishing Call Protection**

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)](https://python.org)
[![Claude](https://img.shields.io/badge/Claude-Opus%204-8B5CF6?style=flat-square)](https://anthropic.com)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)
[![Legal](https://img.shields.io/badge/Legal%20Use-Only-red?style=flat-square)](#disclaimer)

---

## 🎯 Why AI Voice Fraud is Dangerous

AI voice cloning tools (ElevenLabs, Murf, Resemble AI, Eleven, VALL-E) can clone a human voice from **under 3 seconds** of sample audio. Attackers exploit this for **vishing** — calling victims while impersonating:

- 👨‍👧 Family members in distress ("I've been arrested, send bail money")
- 🏦 Bank fraud departments ("Your account is compromised, verify your PIN")
- 🏛️ Government agencies (IRS, SSA, police impersonation)
- 👔 Corporate executives (CEO fraud / BEC calls)

Traditional defenses fail because the voice is **indistinguishable to the human ear**. DeepVoice Shield detects the invisible artifacts that AI TTS systems leave behind.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                       DeepVoice Shield v2.0                     │
├──────────────┬──────────────────────────┬───────────────────────┤
│  Audio Input │   Feature Extraction     │   ML Ensemble         │
│  ──────────  │   ─────────────────────  │   ──────────────────  │
│  Microphone  │   MFCCs (13×mean+std)    │   Random Forest (40%) │
│  PyAudio     │   Pitch jitter/shimmer   │   Gradient Boost (35%)│
│  .wav .mp3   │   Spectral shape (7)     │   SVM RBF (25%)       │
│  .ogg .flac  │   Harmonic/percussive    │   Weighted Ensemble   │
│  .m4a        │   SNR estimation         │   56 feature dims     │
│  pydub       │   ZCR, Chroma, LUFS      │                       │
└──────────────┴──────────────────────────┴───────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Threat Scoring Engine                       │
│   Acoustic Risk (55%) + Claude Semantic Score (45%) = ThreatScore│
│   EMA smoothing → CLEAR / LOW / MEDIUM / HIGH / CRITICAL       │
└─────────────────────────────────────────────────────────────────┘
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
┌─────────────────────────┐     ┌─────────────────────────────────┐
│  Claude Semantic Layer  │     │          Session Manager        │
│  ─────────────────────  │     │  ────────────────────────────   │
│  Whisper STT transcript │     │  Rolling 120-point ring buffer  │
│  Every 30 seconds       │     │  Threat distribution tracking   │
│  SE tactic detection    │     │  JSON report export             │
│  MITRE ATT&CK mapping   │     │  Session statistics             │
│  Urgency indicators     │     │                                 │
│  Sensitive data requests│     │                                 │
└─────────────────────────┘     └─────────────────────────────────┘
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
┌─────────────────────────┐     ┌─────────────────────────────────┐
│   Tkinter Desktop UI    │     │   Flask + SocketIO Web UI       │
│  Dark-mode arc meter    │     │  Real-time confidence ring      │
│  Canvas waveform        │     │  Chart.js timeline              │
│  Threat badge           │     │  Model breakdown bars           │
│  Claude flag panel      │     │  Claude transcript panel        │
│  Alert popups           │     │  Alert toasts                   │
└─────────────────────────┘     └─────────────────────────────────┘
```

---

## ⚙️ Feature Extraction Details (56 Dimensions)

| Group | Features | Why it Matters |
|---|---|---|
| **MFCCs** | 13 mean + 13 std | Core vocal tract fingerprint; AI voices have unnaturally flat distributions |
| **Delta MFCCs** | 3 summary values | Rate-of-change; humans show dynamic transitions, AI is smooth |
| **Pitch** | mean, std, range, jitter, shimmer | Jitter >1% and shimmer >3% are human; AI TTS is perfectly smooth |
| **Spectral** | centroid, rolloff, flatness, contrast, bandwidth | AI has high flatness (tonal uniformity); humans are spectrally variable |
| **Harmonic/Percussive** | H energy, P energy, H/P ratio | Humans generate natural plosives/fricatives; AI lacks percussive transients |
| **Voice Activity** | RMS mean/std, silence ratio, ZCR, dynamic range | Humans breathe — creating micro-silences AI systems don't replicate |
| **SNR** | SNR (dBFS), noise floor | AI TTS has studio-clean SNR (>30dB); real calls have natural noise |
| **Chroma** | mean, std, max | Captures vowel space structure and tonal variation |
| **Loudness** | LUFS proxy | Overall amplitude behavior |

---

## 🤖 ML Ensemble

Three classifiers with calibrated probability outputs:

| Model | Weight | Strength |
|---|---|---|
| Random Forest (200 trees) | 40% | Fast, interpretable, good feature importance |
| Gradient Boosted Trees (150 est.) | 35% | Highest accuracy on non-linear feature interactions |
| SVM RBF (calibrated) | 25% | Strong generalization to unseen TTS engines |

All predictions are **probability-calibrated** via isotonic regression. Output is a human confidence score from 0–100%.

> **Note:** The shipped model is trained on synthetic data following acoustic literature on human vs. AI voice characteristics. For production use, replace with real CommonVoice + AI-generated TTS samples.

---

## 🛠️ Installation

### Prerequisites
- Python 3.9+
- Windows: Install PyAudio via `pipwin` or pre-built wheel

```bash
# 1. Clone
git clone https://github.com/yourname/deepvoice-shield.git
cd deepvoice-shield

# 2. Create virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt

# Windows PyAudio workaround (if pip install fails):
pip install pipwin
pipwin install pyaudio

# 4. Configure API key
copy .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

---

## 🚀 Usage

### Real-time Microphone Analysis

```bash
# Tkinter desktop dashboard (default)
python deepvoice.py --realtime

# Web dashboard in browser
python deepvoice.py --realtime --web

# Specify audio input device
python deepvoice.py --realtime --device 2
```

### Analyze a Recording

```bash
# Tkinter UI
python deepvoice.py --file call_recording.wav

# Web dashboard
python deepvoice.py --file suspect_call.mp3 --web
```

### Utilities

```bash
# List available audio input devices
python deepvoice.py --list-devices

# Force retrain ML model
python deepvoice.py --retrain
```

---

## 📊 Dashboard Features

### Tkinter (Desktop)
- 🔵 **Arc confidence meter** — animated, color-coded by threat level
- 📈 **Canvas waveform** — 20fps custom renderer
- 📋 **Session stats** — chunks, avg/min confidence, alert count
- 🚨 **Alert popup** — modal dialog when confidence < 60%
- 📝 **Transcript panel** — live STT output
- 🤖 **Claude flags panel** — red-highlighted social engineering indicators

### Web Dashboard (`--web`)
- 🔵 **SVG confidence ring** — smooth CSS transitions
- 📈 **Chart.js timeline** — rolling 6-minute window
- 📊 **Model breakdown bars** — RF / GBT / SVM per-model confidence
- 🚨 **Alert toasts** — non-blocking popups
- 📝 **Transcript + Claude flags** — live via WebSocket (Socket.IO)

---

## 📁 Session Reports

Every session auto-saves to `logs/session_YYYYMMDD_HHMMSS.json`:

```json
{
  "meta": { "tool": "DeepVoice Shield v2.0", "session_id": "...", "generated_at": "..." },
  "stats": {
    "total_chunks": 42,
    "avg_confidence": 87.3,
    "min_confidence": 54.1,
    "alert_count": 2,
    "highest_threat": "HIGH"
  },
  "threat_distribution": { "CLEAR": 30, "LOW": 8, "MEDIUM": 3, "HIGH": 1 },
  "claude_reports": [...],
  "events": [...]
}
```

---

## 🎯 Threat Levels

| Level | Confidence | Meaning | Action |
|---|---|---|---|
| ✅ **CLEAR** | >85% | Strong human indicators | Monitor normally |
| 🟡 **LOW** | 70–85% | Minor anomalies | Remain cautious |
| ⚠️ **MEDIUM** | 55–70% | Suspicious patterns | Do not share personal info |
| 🔴 **HIGH** | 40–55% | AI likely | End call, verify via official channel |
| 🚨 **CRITICAL** | <40% | AI deepfake + social engineering | **HANG UP IMMEDIATELY** |

---

## 📈 Accuracy

Testing on synthetic dataset (2000 samples × 56 features):

| Model | Accuracy |
|---|---|
| Random Forest | ~96% |
| Gradient Boost | ~97% |
| SVM (calibrated) | ~95% |
| **Ensemble** | **~97–98%** |

> Real-world accuracy against production TTS systems will vary. Deploy a real training dataset (CommonVoice + ElevenLabs/Murf samples) for production-grade performance.

---

## 🔒 Disclaimer

> **⚠️ LEGAL WARNING**
>
> This software is provided for **defensive security research and personal protection only**.
>
> - **ONLY** use on calls where **you are an active participant**.
> - **ONLY** use where you have **legal authority** to analyze the audio.
> - Recording or analyzing calls without consent may violate wiretapping laws in your jurisdiction.
> - The authors accept **no liability** for misuse.
>
> This tool is **not** a law enforcement or surveillance instrument.

---

## 🗺️ Roadmap

- [ ] Real CommonVoice + TTS dataset training pipeline
- [ ] ONNX model export for edge deployment
- [ ] Phone call integration via VoIP SIP tap
- [ ] Email + Slack alerting on CRITICAL detections
- [ ] REST API mode for integration with SIEM platforms

---

*Built with ❤️ for defenders. Stay safe.*
