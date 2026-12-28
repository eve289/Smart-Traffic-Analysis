"""诊断边界行为，避免把无检测、无跟踪和回调错误混为一谈。"""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from traffic_pipeline import CountingConfig, VehicleCounter
from tracking_diagnostics import DiagnosticsRecorder, tracker_argument, tracker_snapshot


class DiagnosticsTests(unittest.TestCase):
    def test_profile_validation_and_yaml(self):
        for profile, filename in [("bytetrack_default", "bytetrack.yaml"),
                                  ("botsort_default", "botsort.yaml"),
                                  ("bytetrack_sensitive", "bytetrack_sensitive.yaml")]:
            CountingConfig(tracker_profile=profile).validate()
            self.assertEqual(Path(tracker_argument(profile)).name, filename)
        with self.assertRaises(ValueError):
            CountingConfig(tracker_profile="other").validate()
        with self.assertRaises(ValueError):
            CountingConfig(show_detection_boxes=True).validate()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = root / "cfg" / "trackers"
            cfg.mkdir(parents=True)
            original = cfg / "botsort.yaml"
            original.write_text("tracker_type: botsort\n")
            snapshot = tracker_snapshot("botsort_default",
                                        SimpleNamespace(__file__=str(root / "__init__.py")), root)
            self.assertEqual((root / snapshot).read_bytes(), original.read_bytes())

    def test_empty_frame_and_lifecycle_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            counter = VehicleCounter(CountingConfig())
            empty = SimpleNamespace(results=[SimpleNamespace(boxes=None)])
            box = (7, "car", .8, (10, 30, 20, 40))
            with DiagnosticsRecorder(root) as recorder:
                recorder.capture(empty)
                recorder.record([box], 1, 25)
                counter.observe(7, "car", .8, 15, 40, 100, 100, 1, 25)
                recorder.capture(empty)
                recorder.record([], 2, 25)
                recorder.capture(empty)
                recorder.record([box], 3, 25)
                counter.observe(7, "car", .8, 15, 40, 100, 100, 3, 25)
                summary = recorder.finish(counter)
            row = pd.read_csv(root / "track_summary.csv").iloc[0]
            self.assertEqual(row["missing_frames_between"], 1)
            self.assertEqual(row["max_missing_gap"], 1)
            self.assertEqual(row["observed_frames"], 2)
            self.assertEqual(row["counted"], 0)
            self.assertEqual(summary["frames"], 3)
            self.assertTrue(pd.read_csv(root / "detections.csv").empty)

    def test_callback_rejects_late_or_missing_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            with DiagnosticsRecorder(directory) as recorder:
                with self.assertRaisesRegex(RuntimeError, "未获得"):
                    recorder.record([], 1, 25)
                with self.assertRaisesRegex(RuntimeError, "已晚于"):
                    recorder.capture(SimpleNamespace(results=[
                        SimpleNamespace(boxes=SimpleNamespace(id=object()))]))
                recorder.capture(SimpleNamespace(results=[SimpleNamespace(boxes=None)]))
                with self.assertRaisesRegex(RuntimeError, "重复"):
                    recorder.capture(SimpleNamespace(results=[SimpleNamespace(boxes=None)]))


if __name__ == "__main__":
    unittest.main()
