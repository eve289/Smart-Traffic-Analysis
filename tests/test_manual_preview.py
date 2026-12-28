"""纯计数线预览：缓存与实际 FFmpeg 画线验证，不依赖 GPU。"""
import hashlib
import importlib.util
import importlib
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
            self.assertEqual(a, self.app.manual_preview_target(None, source, replace(
                self.config, roi_enabled=True, roi_x_range=(.1, .95), roi_y_range=(.35, .95))))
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

    def test_custom_cache_changes_with_endpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.mp4"
            source.write_bytes(b"video")
            cfg = replace(self.config, line_mode="custom", custom_lines=(((.2,.2),(.8,.8)),))
            a = self.app.manual_preview_target(None, source, cfg)
            self.assertNotEqual(a, self.app.manual_preview_target(None, source, self.config))
            self.assertEqual(a, self.app.manual_preview_target(None, source, replace(cfg, confidence=.6)))
            self.assertNotEqual(a, self.app.manual_preview_target(None, source, replace(
                cfg, custom_lines=(((.2,.3),(.8,.8)),))))

    @unittest.skipUnless(ffmpeg_binary(), "FFmpeg unavailable")
    def test_custom_ffmpeg_overlay_compositing(self):
        # 仅读取合成 PNG：验证实际 FFmpeg 覆盖与帧数，不把它当作 OpenCV 渲染测试。
        import struct
        import zlib

        def make_test_overlay(source, config, path):
            # 一张 320x200 的透明 RGBA PNG，中央画一条短黄色斜线。
            pixels = np.zeros((200, 320, 4), dtype=np.uint8)
            for x in range(110, 211):
                y = 100 + (x - 160) // 2
                pixels[y-2:y+3, x] = (255, 255, 0, 255)

            def chunk(kind, data):
                return (struct.pack(">I", len(data)) + kind + data +
                        struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff))

            raw = b"".join(b"\x00" + row.tobytes() for row in pixels)
            png = (b"\x89PNG\r\n\x1a\n"
                   + chunk(b"IHDR", struct.pack(">IIBBBBB", 320, 200, 8, 6, 0, 0, 0))
                   + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
            path.write_bytes(png)

        ffmpeg = ffmpeg_binary()
        cfg = replace(self.config, line_mode="custom")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / "input.mp4", root / "preview.mp4"
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-f", "lavfi",
                            "-i", "color=c=black:s=320x200:r=10:d=1",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)], check=True)
            with patch.object(self.app, "create_line_overlay", side_effect=make_test_overlay):
                self.app.make_manual_preview(source, target, cfg, ffmpeg_exe=ffmpeg)
            raw = subprocess.check_output([ffmpeg, "-loglevel", "error", "-i", str(target),
                                           "-f", "rawvideo", "-pix_fmt", "rgb24", "-threads", "1", "-"])
            frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 200, 320, 3)
            self.assertEqual(len(frames), 10)
            for frame in frames:
                r, g, b = frame[100, 160]
                self.assertGreater(r, 140)
                self.assertGreater(g, 140)
                self.assertLess(b, 100)
                self.assertLess(frame[150, 90].max(), 40)

    @unittest.skipUnless(ffmpeg_binary() and importlib.util.find_spec("cv2"),
                         "实际任意角度预览测试需要 OpenCV 和 FFmpeg")
    def test_real_custom_video_encoding(self):
        import cv2
        self.app.cv2 = cv2
        ffmpeg = ffmpeg_binary()
        cfg = replace(self.config, line_mode="custom", custom_lines=(((.2,.2),(.8,.8)),))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / "input.mp4", root / "preview.mp4"
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-f", "lavfi",
                            "-i", "color=c=black:s=320x200:r=10:d=1",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)], check=True)
            self.app.make_manual_preview(source, target, cfg, ffmpeg_exe=ffmpeg)
            raw = subprocess.check_output([ffmpeg, "-loglevel", "error", "-i", str(target),
                                           "-f", "rawvideo", "-pix_fmt", "rgb24", "-threads", "1", "-"])
            frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 200, 320, 3)
            self.assertEqual(len(frames), 10)
            for frame in frames:
                r, g, b = frame[100, 160]
                self.assertGreater(r, 140)
                self.assertGreater(g, 140)
                self.assertLess(b, 100)
                self.assertLess(frame[150, 90].max(), 40)


if __name__ == "__main__":
    unittest.main()
