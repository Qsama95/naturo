import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from naruto_gestures.background_music import INTRO_TRACK, background_music


class BackgroundMusicTests(unittest.TestCase):
    def test_worker_stops_when_preview_raises(self):
        with tempfile.TemporaryDirectory() as folder, patch("sys.platform", "win32"):
            tracks = Path(folder)
            (tracks / INTRO_TRACK).touch()
            with patch.object(subprocess, "CREATE_NO_WINDOW", 0, create=True), patch.object(subprocess, "Popen") as start:
                start.return_value.poll.return_value = None
                with self.assertRaises(RuntimeError):
                    with background_music(tracks):
                        raise RuntimeError("preview closed")
                start.assert_called_once()
                self.assertEqual(Path(start.call_args.kwargs["env"]["NARUTO_BGM_DIR"]), tracks.resolve())
                start.return_value.terminate.assert_called_once()
                start.return_value.wait.assert_called_once()

    def test_muted_preview_does_not_start_worker(self):
        with tempfile.TemporaryDirectory() as folder, patch("sys.platform", "win32"):
            tracks = Path(folder)
            (tracks / INTRO_TRACK).touch()
            with patch.object(subprocess, "Popen") as start:
                with background_music(tracks, enabled=False):
                    pass
                start.assert_not_called()
