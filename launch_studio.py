"""Open the local studio, reusing an existing instance when available."""
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import webbrowser

URL = "http://127.0.0.1:8765"
ROOT = Path(__file__).resolve().parent


def ready():
    try:
        with urllib.request.urlopen(URL + "/runs", timeout=1) as response:
            return "rows" in json.load(response)
    except (OSError, ValueError):
        return False


def launch():
    existing = ready()
    if not existing:
        print("Starting NutriLens. Keep this window open while using the studio.", flush=True)
        if "--wsl" in sys.argv:
            command = ["wsl.exe", "-d", "Ubuntu-24.04", "--", "bash", "studio_wsl.sh"]
        else:
            command = [sys.executable, "-m", "uvicorn", "studio:app", "--host", "127.0.0.1", "--port", "8765"]
        server = subprocess.Popen(command, cwd=ROOT)
        while not ready():
            if server.poll() is not None:
                print("Startup failed. Check the environment and port 8765. See README.md.")
                return 1
            time.sleep(.5)
    print("NutriLens is ready at " + URL, flush=True)
    if "--no-browser" not in sys.argv:
        webbrowser.open(URL)
    if existing:
        return 0
    try:
        return server.wait()
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(launch())
