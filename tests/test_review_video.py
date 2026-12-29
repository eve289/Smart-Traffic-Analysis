"""历史任务的带线复核，使用临时目录，不修改项目数据。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from test_manual_preview import load_app


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.app = load_app()
        self.app.MANUAL_PREVIEW_ROOT = self.root / "cache"
        self.app.video_info = Mock(return_value=(30., 700, 700/30))
        self.info = dict(processed_frames=700, source_fps=30., config=dict(
            line_y_ratio=.75, left_x_range=[.24,.53], right_x_range=[.57,.87]))
        self.path = self.root / "input.mp4"

    def test_never_use_result_as_original(self):
        for filename in ("counted_video.mp4","browser_preview.mp4"):
            (self.root / filename).write_bytes(b"output")
        self.assertIsNone(self.app.review_source(self.root,dict(input_name="counted_video.mp4")))
        self.path.write_bytes(b"source")
        self.assertEqual(self.app.review_source(self.root,self.info), self.path)

    def test_ambiguous_original(self):
        self.path.write_bytes(b"one")
        (self.root / "input.mov").write_bytes(b"two")
        self.assertIsNone(self.app.review_source(self.root,self.info))
        self.assertEqual(self.app.review_source(self.root,dict(input_name="input.mp4")),self.path)

    def test_frame_count_and_fps(self):
        for key, val in (("processed_frames",699),("source_fps",25)):
            with self.assertRaises(ValueError):
                self.app.verify_review_source(self.path,dict(self.info,**{key:val}))

    def test_resolution(self):
        self.info["detection_region"] = dict(source_width=1280,source_height=720)
        self.app.first_frame = Mock(return_value=Mock(shape=(720,1280,3)))
        self.app.verify_review_source(self.path,self.info)
        self.app.first_frame.return_value.shape = (475,768,3)
        with self.assertRaises(ValueError):
            self.app.verify_review_source(self.path,self.info)

    def test_horizontal(self):
        cfg = self.app.review_geometry(self.info)
        self.assertEqual((cfg.line_y_ratio,cfg.left_x_range,cfg.right_x_range),
                         (.75,(.24,.53),(.57,.87)))

    def test_custom_restores_full_frame(self):
        lines = [[[.36,.43],[.4,.59]],[[.4,.6],[.46,.89]]]
        cfg = self.app.review_geometry(dict(config=dict(line_mode="custom",custom_lines=lines,roi_enabled=True)))
        self.assertEqual(cfg.custom_lines,lines)
        self.assertFalse(cfg.roi_enabled)

    def test_cached_video(self):
        self.path.write_bytes(b"same")
        def encode(source,target,cfg):
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(b"video")
        self.app.make_manual_preview = Mock(side_effect=encode)
        first = self.app.prepare_review(self.path,self.info)
        self.assertEqual(first,self.app.prepare_review(self.path,self.info))
        self.app.make_manual_preview.assert_called_once()
        self.info["config"]["line_y_ratio"] = .6
        self.assertNotEqual(first,self.app.prepare_review(self.path,self.info))
