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

This repo includes a `vercel.json` entry point for deployment experiments. **Full background removal will not behave like the local app on Vercel’s serverless limits** (short timeouts, small disk, no guaranteed FFmpeg/model cache). Use Vercel mainly to host the site shell; use **local `run.bat`** for real processing.

To connect Vercel: import the GitHub repo in the [Vercel dashboard](https://vercel.com/new), leave the root as `.`, and deploy. If the Python bundle is too large, keep using the local server for processing.