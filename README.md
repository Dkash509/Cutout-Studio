# Cutout Studio

Cutout Studio is a local video background remover. Drop a clip, keep the subject, and export a transparent video with the original audio. Nothing is uploaded to a cloud service.

**See it in action:** [https://cutout-studio-6c5d.vercel.app](https://cutout-studio-6c5d.vercel.app)

**Download the source:** [Cutout-Studio-source.zip](Cutout-Studio-source.zip)

**Download the Windows app:** [GitHub Releases](https://github.com/Dkash509/Cutout-Studio/releases)

The Vercel site is the live UI and demo. Real cutouts run on your computer, because the models and FFmpeg are too heavy for Vercel’s serverless limit.

## Screenshots

![Hero with before and after compare](docs/screenshots/hero.png)

![Upload studio](docs/screenshots/studio.png)

![Pick a cut dock](docs/screenshots/dock.png)

![Features and three steps](docs/screenshots/features.png)

## What it does

- Removes backgrounds from MP4, MOV, MKV, WebM, and AVI
- Exports transparent WebM or ProRes 4444 `.mov`, or MP4 with a solid or blurred backdrop
- Keeps the original audio
- Includes people, product, and green-screen presets
- Shows a progress popup while the local engine works

## Windows app

1. Download `Cutout-Studio-Windows.zip` from [Releases](https://github.com/Dkash509/Cutout-Studio/releases) when it is published.
2. Unzip it.
3. Double-click `CutoutStudio.exe`.
4. The studio opens in your browser. Keep the app window open while you work.

No Python install is needed for the Windows app. The first AI cutout may download a model onto your PC.

## Source code

Download [Cutout-Studio-source.zip](Cutout-Studio-source.zip) from this repo, or use GitHub’s **Code → Download ZIP**.

To run from source:

1. Install Python 3.11 or newer.
2. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

3. Start the app with `run.bat`.

To rebuild the Windows app from source:

```bash
.venv\Scripts\pip install -r requirements-build.txt
build_windows.bat
```

Models download on first use and stay on your machine.
