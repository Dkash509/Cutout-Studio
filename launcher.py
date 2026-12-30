import os
import subprocess
import threading
import time
import webbrowser

from paths import app_dir

os.environ.setdefault("U2NET_HOME", str(app_dir() / "models" / "u2net"))

HOST = "127.0.0.1"
PORT = int(os.environ.get("CUTOUT_PORT", "8765"))
URL = f"http://{HOST}:{PORT}"


def open_ui() -> None:
    time.sleep(1.2)
    candidates = [
        os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%LocalAppData%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
    ]
    for exe in candidates:
        if os.path.isfile(exe):
            subprocess.Popen([exe, f"--app={URL}", "--window-size=1280,820"])
            return
    webbrowser.open(URL)


def main() -> None:
    import uvicorn

    from app import app

    threading.Thread(target=open_ui, daemon=True).start()
    print("Cutout Studio")
    print(f"Open {URL} if the browser does not appear.")
    print("Close this window to quit.")
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")


if __name__ == "__main__":
    main()
