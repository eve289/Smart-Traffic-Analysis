"""可复用的视频分析模块：YOLO检测、ByteTrack跟踪、过线计数和车型投票。"""

from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math
import time

import pandas as pd

from counting_geometry import LineCrossingState
from roi_geometry import make_pixel_roi, offset_boxes, validate_roi_ranges
from tracking_diagnostics import (TRACKER_PROFILES, VEHICLE_CLASSES, DiagnosticsRecorder,
                                  extract_boxes, tracker_argument, tracker_snapshot)

VEHICLE_TYPES = ("car", "truck", "bus", "motorcycle")
CLASS_IDS = [2, 3, 5, 7]
EVENT_COLUMNS = [
    "frame", "time_seconds", "track_id", "crossing_class", "class_name",
    "road_segment", "direction", "confidence", "observation_count", "vote_share"
]


@dataclass(frozen=True)
class CountingConfig:
    confidence: float = 0.25
    image_size: int = 640
    line_y_ratio: float = 0.62
    left_x_range: tuple = (0.15, 0.44)
    right_x_range: tuple = (0.58, 0.96)

    line_mode: str = "horizontal"
    custom_lines: tuple = (
        ((0.15, 0.62), (0.44, 0.62)),
        ((0.58, 0.62), (0.96, 0.62)),
    )

    tracker_profile: str = "bytetrack_default"
    diagnostics: bool = False
    show_detection_boxes: bool = False
    show_statistics_panel: bool = True

    roi_enabled: bool = False
    roi_x_range: tuple = (0.10, 0.98)
    roi_y_range: tuple = (0.25, 0.98)

    @property
    def directions(self):
        return ("向下", "向上") if self.line_mode == "horizontal" else ("正向", "反向")

    def validate(self):
        if self.roi_enabled:
            validate_roi_ranges(self.roi_x_range, self.roi_y_range)
        if self.tracker_profile not in TRACKER_PROFILES:
            raise ValueError("未知跟踪器配置")
        if self.show_detection_boxes and not self.diagnostics:
            raise ValueError("显示检测框需要开启诊断日志")
        if not 0 < self.confidence <= 1:
            raise ValueError("置信度必须在 (0, 1] 内")
        if self.image_size <= 0 or not 0 < self.line_y_ratio < 1:
            raise ValueError("图像尺寸或检测线高度不正确")
        if self.line_mode == "horizontal":
            a, b = self.left_x_range
            c, d = self.right_x_range
            if not 0 <= a < b < c < d <= 1:
                raise ValueError("左右道路的检测线范围必须有效且互不重叠")
        elif self.line_mode == "custom":
            if len(self.custom_lines) not in (1, 2):
                raise ValueError("任意角度模式支持一条或两条计数线")
            for a, b in self.custom_lines:
                if len(a) != 2 or len(b) != 2 or not all(
                    math.isfinite(v) and 0 <= v <= 1 for v in (*a, *b)
                ):
                    raise ValueError("端点坐标必须在 0～1 范围内")
                if tuple(a) == tuple(b):
                    raise ValueError("同一计数线的 A、B 端点不能重合")
        else:
            raise ValueError("未知计数线模式")

    def pixel_lines(self, width, height):
        """返回 (名称, A, B)；计数、绘制与人工预览共用同一坐标转换。"""
        if self.line_mode == "horizontal":
            pairs = (
                ((self.left_x_range[0], self.line_y_ratio),
                 (self.left_x_range[1], self.line_y_ratio)),
                ((self.right_x_range[0], self.line_y_ratio),
                 (self.right_x_range[1], self.line_y_ratio)),
            )
            names = ("左侧道路", "右侧道路")
        else:
            pairs = self.custom_lines
            names = ("计数线1", "计数线2")

        def pixel(point):
            x, y = point
            return min(width - 1, int(width * x)), min(height - 1, int(height * y))

        lines = [(name, pixel(a), pixel(b)) for name, (a, b) in zip(names, pairs)]
        if self.line_mode == "custom" and any(a == b for _, a, b in lines):
            raise ValueError("计数线端点在实际画面中重合，请扩大线段范围")
        return lines

    def pixel_roi(self, width, height):
        """关闭 ROI 时完全保留原画面输入；开启时检查全部计数线。"""
        if not self.roi_enabled:
            return None
        return make_pixel_roi(width, height, self.roi_x_range,
                              self.roi_y_range, self.pixel_lines(width, height))


class VehicleCounter:
    """维护每个跟踪ID的过线状态及车型得分，与模型调用解耦。"""

    def __init__(self, config):
        config.validate()
        self.config = config
        self.last_states = {}
        self.custom_states = defaultdict(dict)
        self._pixel_lines = None
        self._frame_size = None
        self.counted_ids = set()
        self.direction_counts = Counter()
        self.class_votes = defaultdict(Counter)
        self.observation_counts = Counter()
        self.events = []

    def road_segment(self, x_ratio):
        a, b = self.config.left_x_range
        c, d = self.config.right_x_range
        if a <= x_ratio <= b:
            return "左侧道路"
        if c <= x_ratio <= d:
            return "右侧道路"
        return None

    def best_class(self, track_id):
        return self.class_votes[track_id].most_common(1)[0][0]

    def observe(self, track_id, class_name, confidence, center_x, center_y,
                width, height, frame_number, fps):
        """记录一次有效跟踪观测，返回该ID当前的投票车型。"""
        if class_name not in VEHICLE_TYPES:
            return None

        self.class_votes[track_id][class_name] += confidence
        self.observation_counts[track_id] += 1
        if self.config.line_mode == "horizontal":
            # 原 V2.0.3 逻辑不变，以便复现实验。
            road = self.road_segment(center_x / width)
            above = center_y < int(height * self.config.line_y_ratio)
            previous = self.last_states.get(track_id)
            if previous is not None and road is not None and track_id not in self.counted_ids:
                prev_above, prev_road = previous
                if prev_road == road and prev_above != above:
                    direction = "向上" if above else "向下"
                    self.record_crossing(track_id, class_name, confidence, road,
                                         direction, frame_number, fps)
            self.last_states[track_id] = (above, road)
        elif track_id not in self.counted_ids:
            if self._frame_size != (width, height):
                self._pixel_lines = self.config.pixel_lines(width, height)
                self._frame_size = (width, height)
                self.custom_states.clear()
            hits = []
            for index, (road, a, b) in enumerate(self._pixel_lines):
                state = self.custom_states[track_id].setdefault(index, LineCrossingState())
                hit = state.observe(a, b, (center_x, center_y))
                if hit is not None:
                    t, direction = hit
                    hits.append((t, index, road, direction))
            if hits:
                # 同一次观测穿过两条线，只保留最先确认的过线。
                _, _, road, direction = min(hits)
                self.record_crossing(track_id, class_name, confidence, road,
                                     direction, frame_number, fps)
                self.custom_states.pop(track_id, None)
        return self.best_class(track_id)

    def record_crossing(self, track_id, class_name, confidence, road, direction, frame_number, fps):
        self.counted_ids.add(track_id)
        self.direction_counts[direction] += 1
        self.events.append({
            "frame": frame_number,
            "time_seconds": round((frame_number - 1) / fps, 3),
            "track_id": track_id,
            "crossing_class": class_name,
            "road_segment": road,
            "direction": direction,
            "confidence": round(confidence, 4),
        })

    def type_counts(self):
        return Counter(self.best_class(track_id) for track_id in self.counted_ids)

    def event_dataframe(self):
        """视频结束后，用全程投票结果确定每条过线记录的最终车型。"""
        rows = []
        for event in self.events:
            track_id = event["track_id"]
            votes = self.class_votes[track_id]
            final_class = self.best_class(track_id)
            total_score = sum(votes.values())
            rows.append({
                **event,
                "class_name": final_class,
                "observation_count": self.observation_counts[track_id],
                "vote_share": round(votes[final_class] / total_score, 4) if total_score else 0,
            })
        return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def draw_counting_lines(frame, config):
    import cv2

    height, width = frame.shape[:2]
    color = (0, 255, 255, 255) if frame.shape[2] == 4 else (0, 255, 255)
    for index, (_, a, b) in enumerate(config.pixel_lines(width, height)):
        cv2.line(frame, a, b, color, 3)
        if config.line_mode == "horizontal":
            labels = [("LEFT" if index == 0 else "RIGHT", a)]
        else:
            labels = [(f"L{index + 1} A", a), (f"L{index + 1} B", b)]
        for label, (x, y) in labels:
            cv2.putText(frame, label, (max(0, min(x, width - 66)), max(15, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    return frame


def draw_roi_boundary(frame, roi):
    """只用于检测配置预览与检测结果，人工计数预览不添加此框。"""
    if roi is not None:
        import cv2
        color = (255, 255, 0)  # BGR 青色
        cv2.rectangle(frame, (roi.x0, roi.y0), (roi.x1-1, roi.y1-1), color, 2)
        cv2.putText(frame, "ROI", (roi.x0, max(15, roi.y0-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    return frame


def analyze_video(input_path, output_dir, model_path, config, progress=None):
    """分析单段本地视频，输出独立结果目录。progress(done, total) 可选。"""
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO

    config.validate()
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    model_path = Path(model_path)

    if not input_path.is_file():
        raise FileNotFoundError(f"找不到输入视频：{input_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"找不到模型权重：{model_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / "counted_video.mp4"
    events_path = output_dir / "crossing_events.csv"
    stats_path = output_dir / "vehicle_statistics.csv"
    metadata_path = output_dir / "run_metadata.json"
    if any(p.exists() for p in (video_path, events_path, stats_path, metadata_path,
                                *(output_dir / name for name in (
                                    "tracker_config.yaml", "detections.csv", "tracked_boxes.csv",
                                    "frame_diagnostics.csv", "track_summary.csv")))):
        raise FileExistsError("结果目录已有分析文件，请使用新的结果目录")

    # 每次重新初始化模型和跟踪器，避免不同视频的ID或跟踪状态混用。
    device = 0 if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == 0 else "CPU"
    model = YOLO(str(model_path))
    # 只接受 COCO 车辆类别索引兼容的检测模型；旧版测试桩不暴露 names。
    names = getattr(model, "names", None)
    if names is not None and any(
        (names.get(i) if isinstance(names, dict) else (names[i] if len(names) > i else None)) != name
        for i, name in VEHICLE_CLASSES.items()
    ):
        raise ValueError("模型的车辆类别索引与 COCO 不兼容")
    counter = VehicleCounter(config)
    tracker_file = tracker_snapshot(config.tracker_profile, ultralytics, output_dir)
    tracker = tracker_argument(config.tracker_profile)
    if tracker_file is not None:
        tracker = str(output_dir / tracker_file)

    cap = cv2.VideoCapture(str(input_path))
    writer = None
    frame_number = 0
    start = time.perf_counter()
    stack = ExitStack()
    diagnostics = None
    diagnostic_summary = None
    source_size = None
    roi = None
    try:
        if config.diagnostics:
            diagnostics = stack.enter_context(DiagnosticsRecorder(output_dir))
            # model.track 首次调用时才会注册官方跟踪回调。
            model.add_callback("on_predict_postprocess_end", diagnostics.capture)
        if not cap.isOpened():
            raise ValueError("无法打开视频，请尝试常见编码的 MP4 文件")

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("无法读取有效的视频帧率")
        reported_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        expected_frames = int(reported_frames) if math.isfinite(reported_frames) and reported_frames > 0 else 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_number += 1
            height, width = frame.shape[:2]
            if writer is None:
                source_size = (width, height)
                roi = config.pixel_roi(width, height)
                out_width, out_height = width + width % 2, height + height % 2
                writer = cv2.VideoWriter(
                    str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                    fps, (out_width, out_height),
                )
                if not writer.isOpened():
                    raise RuntimeError("无法创建输出视频")
            elif source_size != (width, height):
                raise ValueError("视频中出现了变化的帧尺寸")

            inference_frame = roi.crop(frame) if roi is not None else frame
            offset = roi.offset if roi is not None else (0, 0)
            result = model.track(
                inference_frame, persist=True, tracker=tracker, classes=CLASS_IDS,
                conf=config.confidence, imgsz=config.image_size, device=device,
                verbose=False,
            )[0]

            annotated = frame.copy()
            # Ultralytics xyxy 已对应输入图像像素，ROI 只需平移，无需再次缩放。
            tracked = offset_boxes(extract_boxes(result, tracked=True), offset)
            if diagnostics is not None:
                detections = diagnostics.record(tracked, frame_number, fps, detection_offset=offset)
                if config.show_detection_boxes:
                    for _, name, conf, (x1, y1, x2, y2) in detections:
                        cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 165, 255), 1)
                        cv2.putText(annotated, f"DET {name} {conf:.2f}",
                                    (int(x1), max(12, int(y1)-23)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)
            for tid, name, conf, (x1, y1, x2, y2) in tracked:
                cx, cy = (x1 + x2) / 2, y2
                voted = counter.observe(tid, name, conf, cx, cy,
                                       width, height, frame_number, fps)
                if voted is None:
                    continue
                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(annotated, f"ID:{tid} {voted}", (int(x1), max(20, int(y1)-8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                cv2.circle(annotated, (int(cx), int(cy)), 5, (0, 0, 255), -1)

            draw_roi_boundary(annotated, roi)
            draw_counting_lines(annotated, config)
            if config.show_statistics_panel:
                counts = counter.type_counts()
                direction_labels = ("Down", "Up") if config.line_mode == "horizontal" else ("Positive", "Negative")
                labels = [
                    f"Total: {len(counter.counted_ids)}",
                    *[f"{label}: {counter.direction_counts[direction]}"
                      for label, direction in zip(direction_labels, config.directions)],
                    *[f"{name.title()}: {counts[name]}" for name in VEHICLE_TYPES],
                ]
                scale = max(0.42, min(0.9, width / 1600))
                spacing = max(19, round(33 * scale / 0.8))
                panel_width = max(150, round(300 * scale / 0.8))
                cv2.rectangle(annotated, (8, 8), (panel_width, 18 + spacing * len(labels)),
                              (25, 25, 25), -1)
                for index, label in enumerate(labels):
                    cv2.putText(annotated, label, (18, 12 + spacing * (index + 1)),
                                cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)

            # MP4要求偶数尺寸；若源帧为奇数尺寸，仅在输出右侧/底部补齐。
            if annotated.shape[1] != out_width or annotated.shape[0] != out_height:
                if width + width % 2 != out_width or height + height % 2 != out_height:
                    raise ValueError("视频中出现了变化的帧尺寸")
                annotated = cv2.copyMakeBorder(annotated, 0, out_height-height,
                                               0, out_width-width, cv2.BORDER_CONSTANT)
            writer.write(annotated)
            if progress and (frame_number == 1 or frame_number % 5 == 0):
                progress(frame_number, expected_frames)

        if diagnostics is not None:
            diagnostic_summary = diagnostics.finish(counter)
    finally:
        stack.close()
        cap.release()
        if writer is not None:
            writer.release()

    elapsed = time.perf_counter() - start
    if frame_number == 0:
        raise ValueError("视频没有可读取的帧")

    df = counter.event_dataframe()
    df.to_csv(events_path, index=False, encoding="utf-8-sig")
    summary = df.groupby(["road_segment", "direction", "class_name"]).size().reset_index(name="count")
    summary.to_csv(stats_path, index=False, encoding="utf-8-sig")
    metadata = {
        "input_name": input_path.name, "model": model_path.name,
        "tracker": "BoT-SORT" if config.tracker_profile == "botsort_default" else "ByteTrack",
        "tracker_profile": config.tracker_profile, "tracker_config": tracker_file,
        "ultralytics_version": getattr(ultralytics, "__version__", None),
        "diagnostics_summary": diagnostic_summary, "device": device_name,
        "config": asdict(config), "input_reported_frames": expected_frames,
        "detection_region": {
            "mode": "roi_crop" if roi is not None else "full_frame",
            "source_width": source_size[0], "source_height": source_size[1],
            "inference_width": roi.width if roi is not None else source_size[0],
            "inference_height": roi.height if roi is not None else source_size[1],
            "roi_xyxy": roi.xyxy if roi is not None else None,
            "roi_bounds": "right_bottom_exclusive",
            "box_coordinate_space": "source_frame_pixels",
        },
        "processed_frames": frame_number, "source_fps": fps,
        "duration_seconds": frame_number / fps, "processing_seconds": elapsed,
        "processing_fps": frame_number / elapsed if elapsed > 0 else None,
        "crossing_count": len(df),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    if progress:
        progress(frame_number, frame_number)
    return metadata
