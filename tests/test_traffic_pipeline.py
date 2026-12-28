"""核心业务逻辑测试，无需显卡或模型权重。"""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from traffic_pipeline import CountingConfig, VehicleCounter, analyze_video


class CounterTests(unittest.TestCase):
    def setUp(self):
        self.counter = VehicleCounter(CountingConfig())

    def see(self, tid, name, conf, x, y, frame):
        return self.counter.observe(tid, name, conf, x, y, 100, 100, frame, 25)

    def test_down_once_and_vote_changes_after_crossing(self):
        self.see(2, "truck", .8, 30, 50, 1)
        self.see(2, "bus", .57, 30, 63, 2)
        self.see(2, "truck", .85, 30, 70, 3)
        self.see(2, "truck", .8, 30, 50, 4)
        self.see(2, "truck", .8, 30, 70, 5)
        df = self.counter.event_dataframe()
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["crossing_class"], "bus")
        self.assertEqual(df.iloc[0]["class_name"], "truck")
        self.assertEqual(df.iloc[0]["direction"], "向下")
        self.assertEqual(df.iloc[0]["observation_count"], 5)
        self.assertAlmostEqual(df.iloc[0]["time_seconds"], .04)

    def test_up_and_outside_segments(self):
        self.see(1, "car", .8, 70, 80, 1)
        self.see(1, "car", .9, 70, 50, 2)
        self.see(3, "car", .9, 50, 50, 1)
        self.see(3, "car", .9, 50, 80, 2)
        df = self.counter.event_dataframe()
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["direction"], "向上")

    def test_no_cross_if_first_seen_below_or_road_changes(self):
        self.see(2, "truck", .8, 30, 80, 1)
        self.see(3, "car", .8, 30, 50, 1)
        self.see(3, "car", .8, 70, 80, 2)
        self.assertTrue(self.counter.event_dataframe().empty)

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            CountingConfig(left_x_range=(.1, .7), right_x_range=(.6, .9)).validate()


class Tensor:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def int(self):
        return self

    def tolist(self):
        return self.values


class MockedPipelineTest(unittest.TestCase):
    def test_pipeline_outputs_and_dashboard_aggregation(self):
        self.check_pipeline(CountingConfig(), {"向上", "向下"})

    def test_custom_pipeline_outputs_and_dashboard_aggregation(self):
        config = CountingConfig(line_mode="custom", custom_lines=(
            ((.15, .60), (.44, .65)), ((.58, .65), (.96, .60)),
        ))
        self.check_pipeline(config, {"正向", "反向"})

    def test_pipeline_with_diagnostics_and_sensitive_tracker(self):
        self.check_pipeline(CountingConfig(
            diagnostics=True, show_detection_boxes=True,
            show_statistics_panel=False, tracker_profile="bytetrack_sensitive",
        ), {"向上", "向下"})

    def test_roi_horizontal_with_diagnostics(self):
        self.check_pipeline(CountingConfig(
            roi_enabled=True, roi_x_range=(.10, .98), roi_y_range=(.05, .95),
            diagnostics=True, show_detection_boxes=True,
            show_statistics_panel=False,
        ), {"向上", "向下"})

    def test_roi_custom_without_diagnostics(self):
        self.check_pipeline(CountingConfig(
            roi_enabled=True, roi_x_range=(.10, .98), roi_y_range=(.05, .95),
            line_mode="custom", custom_lines=(
                ((.15, .60), (.44, .65)), ((.58, .65), (.96, .60)),
            ),
        ), {"正向", "反向"})

    def check_pipeline(self, config, expected_directions):
        # 假视频与假跟踪结果，仅验证数据流程，不代表模型检测准确率。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, model, out = root / "input.mp4", root / "model.pt", root / "results"
            source.write_bytes(b"mock")
            model.write_bytes(b"mock")

            class FakeCap:
                def __init__(self, path):
                    self.index = 0

                def isOpened(self):
                    return True

                def get(self, prop):
                    return {1: 25, 2: 4}[prop]

                def read(self):
                    self.index += 1
                    frame = np.zeros((100, 200, 3), np.uint8)
                    # X/Y 渐变用于验证真实裁剪原点，不只验证数组尺寸。
                    frame[:, :, 0] = np.arange(200)
                    frame[:, :, 1] = np.arange(100)[:, None]
                    return (True, frame) if self.index <= 4 else (False, None)

                def release(self):
                    pass

            class FakeWriter:
                def __init__(self, path, *args):
                    self.path = Path(path)
                    self.writes = 0

                def isOpened(self):
                    return True

                def write(self, frame):
                    assert frame.shape == (100, 200, 3)
                    assert tuple(frame[0, 0, :2]) == (0, 0)
                    self.writes += 1

                def release(self):
                    self.path.write_bytes(str(self.writes).encode())

            # 同一卡车先为 truck，过线时为 bus，之后恢复 truck；另一辆车向上过线。
            records = [
                ([[50, 20, 70, 50], [130, 50, 150, 80]], [7, 2]),
                ([[50, 30, 70, 65], [130, 20, 150, 50]], [5, 2]),
                ([[50, 40, 70, 75], [130, 15, 150, 45]], [7, 2]),
                ([[50, 50, 70, 90], [130, 10, 150, 40]], [7, 2]),
            ]

            class FakeYOLO:
                def __init__(self, *args):
                    self.index = 0
                    self.callbacks = []

                def add_callback(self, name, callback):
                    if name != "on_predict_postprocess_end":
                        raise AssertionError(name)
                    self.callbacks.append(callback)

                def track(self, *args, **kwargs):
                    xyxy, cls = records[self.index]
                    self.index += 1
                    assert kwargs["persist"] is True
                    if config.roi_enabled:
                        assert args[0].shape == (90, 176, 3)
                        assert tuple(args[0][0, 0, :2]) == (20, 5)
                        assert args[0].flags.c_contiguous
                        dx, dy = 20, 5
                    else:
                        assert args[0].shape == (100, 200, 3)
                        dx, dy = 0, 0
                    # 模型输出相对实际推理输入原点，模拟 Ultralytics 的 xyxy。
                    def local(box):
                        x1, y1, x2, y2 = box
                        return [x1-dx, y1-dy, x2-dx, y2-dy]
                    xyxy = [local(box) for box in xyxy]
                    names = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
                    raw = types.SimpleNamespace(
                        boxes=types.SimpleNamespace(
                            xyxy=Tensor(xyxy + [local([25, 10, 30, 15])]),
                            id=None, cls=Tensor(cls + [3]), conf=Tensor([.8, .9, .16]),
                        ), names=names,
                    )
                    for callback in self.callbacks:
                        callback(types.SimpleNamespace(results=[raw]))
                    if config.tracker_profile == "bytetrack_sensitive":
                        assert Path(kwargs["tracker"]).name == "tracker_config.yaml"
                    boxes = types.SimpleNamespace(
                        xyxy=Tensor(xyxy), id=Tensor([2, 1]),
                        cls=Tensor(cls), conf=Tensor([.8, .9]),
                    )
                    return [types.SimpleNamespace(
                        boxes=boxes, names={2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
                    )]

            rectangles, circles = [], []
            cv = types.SimpleNamespace(
                VideoCapture=FakeCap, VideoWriter=FakeWriter,
                VideoWriter_fourcc=lambda *args: 0, CAP_PROP_FPS=1, CAP_PROP_FRAME_COUNT=2,
                FONT_HERSHEY_SIMPLEX=0, rectangle=lambda *args: rectangles.append(args[1:]),
                putText=lambda *args: None, circle=lambda *args: circles.append(args[1:]), line=lambda *args: None,
            )
            torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
            with patch.dict(sys.modules, {
                "cv2": cv, "torch": torch, "ultralytics": types.SimpleNamespace(YOLO=FakeYOLO),
                "streamlit": types.ModuleType("streamlit"),
            }):
                progress = []
                metadata = analyze_video(source, out, model, config,
                                         progress=lambda done, total: progress.append((done, total)))
                df = pd.read_csv(out / "crossing_events.csv")
                self.assertEqual(metadata["processed_frames"], 4)
                self.assertEqual(metadata["crossing_count"], 2)
                self.assertEqual((out / "counted_video.mp4").read_bytes(), b"4")
                self.assertEqual(pd.read_csv(out / "vehicle_statistics.csv")["count"].sum(), 2)
                self.assertEqual(json.loads((out / "run_metadata.json").read_text())["device"], "CPU")
                self.assertEqual(progress[-1], (4, 4))
                self.assertEqual(df.loc[df.track_id == 2, "class_name"].iloc[0], "truck")
                self.assertEqual(df.loc[df.track_id == 2, "crossing_class"].iloc[0], "bus")
                self.assertEqual(set(df.direction), expected_directions)
                self.assertEqual(metadata["config"]["line_mode"], config.line_mode)
                region = metadata["detection_region"]
                self.assertEqual(region["source_width"], 200)
                self.assertEqual(region["source_height"], 100)
                self.assertEqual(region["box_coordinate_space"], "source_frame_pixels")
                self.assertIn(((50, 20), (70, 50), (0, 255, 0), 2), rectangles)
                self.assertEqual(circles[0][0], (60, 50))
                if config.roi_enabled:
                    self.assertEqual(region["mode"], "roi_crop")
                    self.assertEqual(region["roi_xyxy"], [20, 5, 196, 95])
                    self.assertEqual((region["inference_width"], region["inference_height"]), (176, 90))
                    self.assertIn(((20, 5), (195, 94), (255, 255, 0), 2), rectangles)
                else:
                    self.assertEqual(region["mode"], "full_frame")
                    self.assertIsNone(region["roi_xyxy"])
                    self.assertEqual((region["inference_width"], region["inference_height"]), (200, 100))
                if config.diagnostics:
                    self.assertEqual(metadata["diagnostics_summary"]["detection_boxes"], 12)
                    self.assertEqual(metadata["diagnostics_summary"]["tracked_boxes"], 8)
                    self.assertEqual(metadata["diagnostics_summary"]["unique_track_ids"], 2)
                    detections = pd.read_csv(out / "detections.csv")
                    self.assertEqual(len(detections), 12)
                    self.assertEqual((detections.class_name == "motorcycle").sum(), 4)
                    frames = pd.read_csv(out / "frame_diagnostics.csv")
                    self.assertEqual(frames.detection_minus_tracked.tolist(), [1]*4)
                    tracks = pd.read_csv(out / "track_summary.csv")
                    self.assertEqual(tracks.observed_frames.tolist(), [4, 4])
                    self.assertEqual(tracks.counted.tolist(), [1, 1])
                    tracked = pd.read_csv(out / "tracked_boxes.csv")
                    self.assertEqual(len(tracked), 8)
                    coords = ["x1", "y1", "x2", "y2", "anchor_x", "anchor_y"]
                    self.assertEqual(tracked.iloc[0][coords].tolist(), [50, 20, 70, 50, 60, 50])
                    self.assertEqual(detections.iloc[0][coords].tolist(), [50, 20, 70, 50, 60, 50])
                    self.assertEqual(detections.iloc[2][coords].tolist(), [25, 10, 30, 15, 27.5, 15])
                    self.assertEqual(tracks.loc[tracks.track_id == 2, "first_anchor_y"].iloc[0], 50)
                    self.assertIn(((25, 10), (30, 15), (0, 165, 255), 1), rectangles)
                    if config.tracker_profile == "bytetrack_sensitive":
                        self.assertIn("track_buffer: 60", (out / "tracker_config.yaml").read_text())
                else:
                    self.assertFalse((out / "detections.csv").exists())

                spec = importlib.util.spec_from_file_location("dashboard_test", ROOT / "dashboard" / "app.py")
                app = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(app)
                flow = app.calculate_flow(df, 25, 4, 5)
                self.assertEqual(flow["过线车辆数"].tolist(), [2])
                self.assertEqual(app.summarize(df).tolist(), [1, 1, 0, 0])
                self.assertEqual(len(app.read_events(out / "crossing_events.csv")), 2)

                # 已有同名输出不能被覆盖。
                with self.assertRaises(FileExistsError):
                    analyze_video(source, out, model, CountingConfig())


if __name__ == "__main__":
    unittest.main()
