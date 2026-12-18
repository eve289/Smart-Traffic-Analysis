"""纯计数线预览：缓存与实际 FFmpeg 画线验证，不依赖 GPU。"""
import hashlib
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from traffic_pipeline import CountingConfig


def load_app():
    spec = importlib.util.spec_from_file_location("manual_preview_test_app", ROOT / "dashboard" / "app.py")
    app = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"cv2": types.ModuleType("cv2"), "streamlit": types.ModuleType("streamlit")}):
        spec.loader.exec_module(app)
    return app


def ffmpeg_binary():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return shutil.which("ffmpeg")


class ManualPreviewTests(unittest.TestCase):
    def setUp(self):
        self.app = load_app()
        self.config = CountingConfig(line_y_ratio=.75, left_x_range=(.24,.53), right_x_range=(.57,.87))

    def test_cache_depends_on_video_and_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            source.write_bytes(b"video A")
            a = self.app.manual_preview_target(None, source, self.config)
            self.assertEqual(a, self.app.manual_preview_target(None, source, replace(self.config, confidence=.5)))
            self.assertNotEqual(a, self.app.manual_preview_target(None, source, replace(self.config, line_y_ratio=.7)))
            self.assertNotEqual(a, self.app.manual_preview_target(None, source, replace(self.config, left_x_range=(.2,.52))))
            source.write_bytes(b"video B")
            self.assertNotEqual(a, self.app.manual_preview_target(None, source, self.config))

    @unittest.skipUnless(ffmpeg_binary(), "FFmpeg unavailable")
    def test_real_video_encoding(self):
        ffmpeg = ffmpeg_binary()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / "source.mp4", root / "out" / "preview.mp4"
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-f", "lavfi",
                            "-i", "color=c=black:s=320x200:r=10:d=1",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)], check=True)
            old_hash = hashlib.sha256(source.read_bytes()).digest()
            self.app.make_manual_preview(source, target, self.config, ffmpeg_exe=ffmpeg)
            self.assertTrue(target.is_file())
            self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), old_hash)
            raw = subprocess.check_output([ffmpeg,"-loglevel","error","-i",str(target),
                                          "-f","rawvideo","-pix_fmt","rgb24","-threads","1","-"])
            frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 200, 320, 3)
            self.assertEqual(len(frames),10)
            for frame in frames:
                for x in (120, 225):
                    r,g,b = frame[150,x]
                    self.assertGreater(r, 140)
                    self.assertGreater(g, 140)
                    self.assertLess(b, 100)
                # 中央隔离带与非计数线处应仍为黑色。
                self.assertLess(frame[150,176].max(), 40)
                self.assertLess(frame[50,120].max(), 40)


if __name__ == "__main__":
    unittest.main()
