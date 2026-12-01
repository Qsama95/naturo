"""Run the Windows soundtrack player for the lifetime of the live preview."""

import base64
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

INTRO_TRACK = "naruto_the-raising-fighting-spirit.mp3"


@contextmanager
def background_music(directory, *, enabled=True):
    process = None
    if enabled and sys.platform == "win32" and (directory / INTRO_TRACK).is_file():
        script = Path(__file__).with_name("play_background_music.ps1")
        try:
            encoded = base64.b64encode(script.read_text(encoding="utf-8").encode("utf-16-le"))
            process = subprocess.Popen(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-STA",
                 "-EncodedCommand", encoded.decode("ascii")],
                env={**os.environ, "NARUTO_BGM_DIR": str(directory.resolve()),
                     "NARUTO_BGM_INTRO": INTRO_TRACK, "NARUTO_BGM_PARENT_PID": str(os.getpid())},
                stdin=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except OSError as error:
            print(f"Could not start background music: {error}", file=sys.stderr)

    try:
        yield
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait()
