"""Run the participant application first, then open the BioSpeller operator UI."""

from contextlib import ExitStack
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen
import webbrowser

ROOT = Path(__file__).resolve().parent
SPELLER = ROOT / "speller1p"
P300_APP = ROOT / "p300_app"
PORT = 8770
URL = f"http://127.0.0.1:{PORT}/"


def configure_bridge() -> None:
    path = SPELLER / "stimulus_kit" / "modules" / "p300_app_bridge" / "settings.json"
    settings = json.loads(path.read_text(encoding="utf-8"))
    settings["p300_app_dir"] = str(P300_APP)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(settings, ensure_ascii=False, indent=4) + "\n", encoding="utf-8")
    pending.replace(path)


def check_port() -> None:
    with socket.socket() as connection:
        connection.settimeout(1)
        if connection.connect_ex(("127.0.0.1", PORT)) == 0:
            raise RuntimeError(f"Port {PORT} is occupied. Close the previous BioSpeller instance first.")


def wait_for_participant_window(process: subprocess.Popen) -> None:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = (callback_type, wintypes.LPARAM)
    user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    user32.IsWindowVisible.argtypes = (wintypes.HWND,)
    user32.GetWindowTextLengthW.argtypes = (wintypes.HWND,)
    found = False

    @callback_type
    def find_visible_window(window: int, _parameter: int) -> bool:
        nonlocal found
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(window, ctypes.byref(owner))
        if owner.value == process.pid and user32.IsWindowVisible(window) and user32.GetWindowTextLengthW(window):
            found = True
            return False
        return True

    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        code = process.poll()
        if code is not None:
            raise RuntimeError(f"P300-LLM exited with status {code}. See logs/p300-app.log.")
        user32.EnumWindows(find_visible_window, 0)
        if found:
            return
        time.sleep(0.2)
    raise RuntimeError("The P300-LLM window did not open. See logs/p300-app.log.")


def wait_for_server(server: subprocess.Popen, participant: subprocess.Popen) -> None:
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        for name, process in (("BioSpeller", server), ("P300-LLM", participant)):
            code = process.poll()
            if code is not None:
                raise RuntimeError(f"{name} exited with status {code}. See its log in logs/.")
        try:
            with urlopen(URL + "api/init", timeout=1) as response:
                payload = json.load(response)
            if any(item["id"] == "modules/p300_app_bridge" for item in payload.get("programs", [])):
                return
        except (URLError, TimeoutError, ValueError):
            pass
        time.sleep(0.2)
    raise RuntimeError("BioSpeller did not start. See logs/biospeller.log.")


def stop(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def main() -> int:
    check_port()
    configure_bridge()
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    with ExitStack() as stack:
        p300_log = stack.enter_context((logs / "p300-app.log").open("wb"))
        participant = subprocess.Popen([sys.executable, "-X", "utf8", "-u", str(P300_APP / "main.py")],
                                       cwd=P300_APP, stdout=p300_log, stderr=subprocess.STDOUT)
        stack.callback(stop, participant)
        wait_for_participant_window(participant)
        speller_log = stack.enter_context((logs / "biospeller.log").open("wb"))
        server = subprocess.Popen([sys.executable, "-X", "utf8", "-u", "-m", "eeg_speller.external.server",
                                   "--port", str(PORT)], cwd=SPELLER, stdout=speller_log, stderr=subprocess.STDOUT)
        stack.callback(stop, server)
        wait_for_server(server, participant)
        manifest = (SPELLER / "models" / "kenlm" / "jonatasgrosman__wav2vec2-large-xlsr-53-russian" / "files.json")
        operator_url = URL + "?fast=kenlm" if manifest.is_file() else URL
        print(f"BioSpeller is ready: {operator_url}\nKeep this window open. Press Ctrl+C to stop both programs.")
        webbrowser.open(operator_url)
        return server.wait()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"[BioSpeller] {error}", file=sys.stderr)
        sys.exit(1)
