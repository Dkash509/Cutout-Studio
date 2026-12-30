# Cutout Studio

Local video background remover with a Motion Fun–inspired web UI. Drop a clip, cut the background, and export transparent video with original audio.

## Run locally (recommended)

Video processing needs FFmpeg, ONNX, and enough CPU/RAM. This is how the app is meant to run.

1. Install Python 3.11+.
2. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

3. Start the server:

```bash
run.bat
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765).

## GitHub

Push this folder to your own GitHub repo. Commits should be made on your machine with your GitHub account so only you appear as the author.

## Vercel

Vercel deploys the **static site only** (`vercel.json` rewrites to `static/index.html`). Python dependencies (ONNX, rembg, OpenCV) are too large for Vercel serverless (500 MB cap).

Import the repo in the [Vercel dashboard](https://vercel.com/new) and deploy. Visitors see the UI and demos; **Remove Background** works only when you run **`run.bat`** locally with the full Python stack.