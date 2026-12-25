r"""Launch the local SWIFFERS app (FastAPI backend + web UI in an app window).

Usage:
    .\.venv\Scripts\python.exe run_app.py
    .\.venv\Scripts\python.exe run_app.py --port 8765 --no-browser
"""

from __future__ import annotations

import argparse
import json
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EDGE_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]


def open_app_window(url: str) -> None:
    edge = shutil.which("msedge")
    candidates = ([edge] if edge else []) + EDGE_CANDIDATES
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            try:
                subprocess.Popen(
                    [candidate, f"--app={url}", "--window-size=1320,880"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return
            except OSError:
                continue
    webbrowser.open(url)


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return False
        except OSError:
            return True


def is_swiffers(url: str, expected_version: str | None = None) -> bool:
    try:
        with urllib.request.urlopen(url + "/api/health", timeout=1.5) as response:
            data = json.loads(response.read().decode("utf-8", errors="replace"))
        if data.get("service") != "swiffers-local":
            return False
        return expected_version is None or data.get("version") == expected_version
    except (OSError, ValueError, urllib.error.URLError):
        return False


def find_free_port(start: int, attempts: int = 20) -> int | None:
    for port in range(start, start + attempts):
        if not port_in_use(port):
            return port
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the local SWIFFERS app")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args(argv)

    try:
        import uvicorn
    except ImportError:
        print("uvicorn fehlt. Bitte ausfuehren: .\\.venv\\Scripts\\python.exe -m pip install -r backend\\requirements.txt")
        return 2

    from backend.app.main import APP_VERSION, create_app

    url = f"http://127.0.0.1:{args.port}"
    if port_in_use(args.port):
        if is_swiffers(url, APP_VERSION):
            print(f"[SWIFFERS] App laeuft bereits auf {url}.")
            if not args.no_browser:
                open_app_window(url)
            return 0
        free_port = find_free_port(args.port + 1)
        if free_port is None:
            print(f"[SWIFFERS] Port {args.port} ist belegt und kein freier Port gefunden.")
            return 3
        print(f"[SWIFFERS] Port {args.port} ist belegt; starte stattdessen auf Port {free_port}.")
        args.port = free_port
        url = f"http://127.0.0.1:{args.port}"

    if not args.no_browser:
        threading.Timer(0.9, open_app_window, args=(url,)).start()

    application = create_app(auto_load=True, device=args.device)
    print(f"SWIFFERS laeuft auf {url}  (Beenden mit Strg+C)")
    try:
        uvicorn.run(application, host="127.0.0.1", port=args.port, log_level="warning")
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
