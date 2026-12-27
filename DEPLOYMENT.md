# Deployment

Two pieces: a FastAPI backend in Docker, and a static frontend that calls it.

> **Don't put this on a public address yet.** There is no login or rate limit. Anyone who can
> reach the backend can read and delete reports, list and enroll contacts, and use up its CPU.

## Backend (Docker)

```bash
docker build -t voiceguard .
docker run -p 8000:8000 -v voiceguard-data:/data \
  -e CORS_ORIGINS=https://your-frontend.example.com voiceguard
```

The build downloads the pretrained models (about 1.3 GB) into the image, so a container starts
without fetching anything. The trained detector (`backend/models/layer_probe.pt`) and message
classifier are in git, so a plain clone has everything the build needs. You can skip the older
model in Git LFS with `GIT_LFS_SKIP_SMUDGE=1 git clone ...`.

**Size:** plan for 4 GB of RAM (it peaked at 2.3 GB on a Mac) and at least 2 CPU cores. Free
512 MB tiers are too small. Run a single instance: live-call rooms are kept in memory.

**Storage:** reports and enrolled voices are written to `/data`. Without a volume they are lost on
every redeploy. The folder must be writable by user ID 1000.

| Variable | Default | |
|---|---|---|
| `CORS_ORIGINS` | `*` | Comma-separated sites allowed to call the API. Set it to your frontend's URL. It isn't access control. |
| `PORT` | `8000` | Most hosts set this themselves. |
| `VG_DATA_DIR` | `/data` | Where reports and enrolled voices are saved. |
| `VG_TRANSCRIPTION__ENGINE` | `off` | `cloud` turns on live transcripts; also set `DEEPGRAM_API_KEY`. This sends call audio to Deepgram and writes part of each transcript to the logs. |

Any setting in `config/config.yaml` can be overridden the same way, as `VG_<SECTION>__<KEY>`.

**Health check:** `GET /health` returns 200 once the voice model has loaded and 503 if it failed.
It also reports the speaker, message, reports and live-call parts separately.

**HTTPS:** browsers only allow microphone access on HTTPS sites (or localhost), and an HTTPS site
can only call an HTTPS backend. The host must also support WebSockets for live calls.

## Frontend (static build)

This is a monorepo: the only Vite/React project lives under `frontend/`,
the repo root has no `package.json`. Two ways to deploy:

### Vercel (git-connected)

A root-level `vercel.json` tells Vercel how to build the `frontend/`
subdirectory regardless of the project's "Root Directory" dashboard setting:
```json
{
  "installCommand": "cd frontend && npm install",
  "buildCommand": "cd frontend && npm run build",
  "outputDirectory": "frontend/dist"
}
```
(If the project's Root Directory is instead set to `frontend` in the Vercel
dashboard, this file is simply not read from there and Vercel's normal
zero-config Vite detection applies -- either configuration works.)

Vercel builds in its own cloud environment and never sees your local
`.env`/`.env.production` files (both gitignored, and irrelevant to a
git-connected build anyway). Set these in the Vercel project's
**Settings -> Environment Variables** (Production) instead:
- `VITE_API_BASE_URL` -- the deployed backend's public URL (e.g. the Render URL)
- `VITE_USE_MOCK` -- `false`

Vite bakes both into the bundle at build time, so they must be set before
triggering a build, not after.

### Manual build + any static host

```
cd frontend
cp .env.production.example .env.production   # set VITE_API_BASE_URL to your backend's public URL
npm run build
```

Deploy the resulting `dist/` folder to any static host (Netlify, GitHub
Pages, S3+CloudFront, or serve it via nginx).

## Local production-style check (no Docker required)

1. `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt` (or reuse an existing venv)
2. `CORS_ORIGINS=http://localhost:4173 uvicorn backend.main:app --host 0.0.0.0 --port 8000` (no `--reload`)
3. `cd frontend && npm run build && npm run preview -- --port 4173`
4. Open the preview URL and exercise upload -> analyze -> result/error.
