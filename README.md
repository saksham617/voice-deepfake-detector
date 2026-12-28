# VoiceGuard: AI voice clone detector

VoiceGuard checks whether a voice is a real person or AI-generated, in uploaded recordings and
live while a call is happening. It is built for scam calls that use cloned voices. It began as a
Smart India Hackathon project (SIH26104).

![The Live call page warning that a voice is likely AI-generated](docs/screenshots/live_call_alert.jpg)

*The Live call page, tested with an ElevenLabs clip in place of the microphone.*

## Results

Measured on 93 real-world clips: 61 fakes (30 original ElevenLabs files, and 31 AI voices replayed
through a speaker and re-recorded) and 32 real voices recorded on phones and laptops. No ElevenLabs
audio was used in training.

| | Fakes caught | Real voices wrongly flagged |
|---|---|---|
| **Uploaded recordings** | **59 of 61** | **0 of 32** |
| **Live calls** (HIGH alert, simulated from the same clips) | **45 of 61** | **0 of 32** |
| Live calls, original last-layer model | 11 of 61 | 1 of 32 |

An upload takes about 1 second on a laptop CPU. A live call is re-scored every second.

### Limits

- **Few speakers.** The real clips come from a handful of people, and the set was looked at many
  times during development, so expect lower accuracy on new voices.
- **Social-media audio is not supported.** On ML-ITW, an independent set of social-media clips,
  the error rate (EER) is 29.3%, and about half the fakes are missed. Published detectors score
  40-50% on the full set; ours was measured on a sample.
- **Not proof.** Treat a warning as a reason to hang up and call back on a number you know.
- **Research use only.** Some training audio is licensed for non-commercial use or has unclear
  rights.

Full numbers and method: [docs/RESULTS.md](docs/RESULTS.md).

## How it works

```mermaid
flowchart LR
    A[Recording or live call] --> B[4-second windows]
    B --> C[Skip windows<br/>without speech]
    C --> D[XLS-R speech model<br/>layers 8-18]
    D --> E[One small classifier<br/>per layer, averaged]
    E --> F[Upload: one verdict]
    E --> G[Live call: rolling risk<br/>and alert]
```

XLS-R is a large speech model pretrained on 128 languages. Detectors usually read its last layer.
Here, the middle layers separated real from synthetic speech much better, so VoiceGuard keeps the
model frozen and trains one small linear classifier on each of layers 8 to 18. The trained part is
about 90 KB.

What else helped was training data: 64 different speech tools, voice clones, real call-centre
audio, clips replayed through a speaker into a phone, and phone, echo, noise and MP3 effects
applied equally to real and fake clips so that neither can be recognised by its recording quality.

## Features

- **Voice check:** upload or record audio and get a verdict.
- **Live call:** listen to a call on speaker and warn while it is happening.
- **Contacts:** enroll a voice, then check whether a new recording is the same person.
- **Message check:** flag phishing language in a text message.
- **Reports:** finished live calls are logged automatically.
- **Accounts:** optional login; each person sees only their own reports and contacts.
- **Android app** (`android-app/`, experimental): call screening and a live risk overlay.

## Run it

You need Python 3.12, Node.js and [ffmpeg](https://ffmpeg.org). The first start downloads about
1.3 GB of pretrained models.

```bash
# The repo also holds an older 1.3 GB model in Git LFS that the app doesn't use; this skips it.
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/saksham617/voice-deepfake-detector.git
cd voice-deepfake-detector
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn backend.main:app --port 8000
```

In a second terminal:

```bash
cd frontend
npm install
VITE_USE_MOCK=false npm run dev
```

Open http://localhost:5173. Without `VITE_USE_MOCK=false` the site shows sample results instead of
using the detector.

Login is off by default for local use. To turn it on, start the backend with
`VG_AUTH__ENABLED=true`. Do this for any server other people can reach.

To host it, see [DEPLOYMENT.md](DEPLOYMENT.md).

## API

| | |
|---|---|
| `POST /auth/signup`, `POST /auth/login`, `POST /auth/logout` | Accounts; other calls then need `Authorization: Bearer <token>` |
| `POST /predict` | Check a recording (`file`) |
| `WS /live-call/ws/stream` | Stream call audio, receive a risk score every second |
| `POST /enroll_speaker`, `POST /verify_speaker`, `GET /contacts` | Voice enrollment and matching |
| `POST /check_message` | Check a text message |
| `POST /report`, `GET /reports`, `DELETE /reports/{id}` | Reports |
| `GET /health` | Whether each model has loaded |

Interactive docs are at http://localhost:8000/docs while the backend is running.

## Project layout

| Path | What's there |
|---|---|
| `backend/` | FastAPI app: detection, live-call streaming, risk scoring |
| `frontend/` | React site, plus a two-device call demo in `frontend/live-call/` |
| `training/` | Model training; `training/layer_probe.py` makes the current model |
| `src/` | Speaker and message checks, reports, and the first baseline models |
| `config/config.yaml` | Audio, model and alert settings |
| `docs/` | [Results](docs/RESULTS.md), [training](docs/TRAINING.md), [architecture](docs/architecture.md) |

## Tests

```bash
.venv/bin/python -m pytest
```

Tests that need datasets outside this repo are skipped when the data isn't there. On every pull
request, GitHub builds the Docker image, uploads a clip to it, and runs the tests inside it.
