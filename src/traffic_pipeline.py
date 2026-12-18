"""可复用的视频分析模块：YOLO检测、ByteTrack跟踪、过线计数和车型投票。"""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math
import time

import pandas as pd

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

    def validate(self):
        if not 0 < self.confidence <= 1:
            raise ValueError("置信度必须在 (0, 1] 内")
        if self.image_size <= 0 or not 0 < self.line_y_ratio < 1:
            raise ValueError("图像尺寸或检测线高度不正确")
        a, b = self.left_x_range
        c, d = self.right_x_range
        if not 0 <= a < b < c < d <= 1:
            raise ValueError("左右道路的检测线范围必须有效且互不重叠")


class VehicleCounter:
    """维护每个跟踪ID的过线状态及车型得分，与模型调用解耦。"""

    def __init__(self, config):
        config.validate()
        self.config = config
        self.last_states = {}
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
        road = self.road_segment(center_x / width)
        above = center_y < int(height * self.config.line_y_ratio)
        previous = self.last_states.get(track_id)

        # 过线条件：道路范围一致、检测线两侧发生变化、ID未计数。
        if previous is not None and road is not None and track_id not in self.counted_ids:
            prev_above, prev_road = previous
            if prev_road == road and prev_above != above:
                direction = "向上" if above else "向下"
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

        self.last_states[track_id] = (above, road)
        return self.best_class(track_id)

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
    y = int(height * config.line_y_ratio)
    for bounds, label in [(config.left_x_range, "LEFT"), (config.right_x_range, "RIGHT")]:
        x1, x2 = [min(width - 1, int(width * x)) for x in bounds]
        cv2.line(frame, (x1, y), (x2, y), (0, 255, 255), 3)
        cv2.putText(frame, label, (x1, max(15, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    return frame


def analyze_video(input_path, output_dir, model_path, config, progress=None):
    """分析单段本地视频，输出独立结果目录。progress(done, total) 可选。"""
    import cv2
    import torch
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
    if any(p.exists() for p in (video_path, events_path, stats_path, metadata_path)):
        raise FileExistsError("结果目录已有分析文件，请使用新的结果目录")

    # 每次重新初始化模型和跟踪器，避免不同视频的ID或跟踪状态混用。
    device = 0 if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == 0 else "CPU"
    model = YOLO(str(model_path))
    counter = VehicleCounter(config)

    cap = cv2.VideoCapture(str(input_path))
    writer = None
    frame_number = 0
    start = time.perf_counter()
    try:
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
                out_width, out_height = width + width % 2, height + height % 2
                writer = cv2.VideoWriter(
                    str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                    fps, (out_width, out_height),
                )
                if not writer.isOpened():
                    raise RuntimeError("无法创建输出视频")

            result = model.track(
                frame, persist=True, tracker="bytetrack.yaml", classes=CLASS_IDS,
                conf=config.confidence, imgsz=config.image_size, device=device,
                verbose=False,
            )[0]

            annotated = frame.copy()
            boxes = result.boxes
            if boxes is not None and boxes.id is not None:
                for box, tid, cls, conf in zip(
                    boxes.xyxy.cpu().tolist(), boxes.id.int().cpu().tolist(),
                    boxes.cls.int().cpu().tolist(), boxes.conf.cpu().tolist(),
                ):
                    name = result.names[int(cls)]
                    x1, y1, x2, y2 = box
                    cx, cy = (x1 + x2) / 2, y2
                    voted = counter.observe(
                        int(tid), name, float(conf), cx, cy,
                        width, height, frame_number, fps,
                    )
                    if voted is None:
                        continue
                    cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(annotated, f"ID:{tid} {voted}", (int(x1), max(20, int(y1)-8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                    cv2.circle(annotated, (int(cx), int(cy)), 5, (0, 0, 255), -1)

            draw_counting_lines(annotated, config)
            counts = counter.type_counts()
            labels = [
                f"Total: {len(counter.counted_ids)}",
                f"Down: {counter.direction_counts['向下']}",
                f"Up: {counter.direction_counts['向上']}",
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

    finally:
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
        "tracker": "ByteTrack", "device": device_name,
        "config": asdict(config), "input_reported_frames": expected_frames,
        "processed_frames": frame_number, "source_fps": fps,
        "duration_seconds": frame_number / fps, "processing_seconds": elapsed,
        "processing_fps": frame_number / elapsed if elapsed > 0 else None,
        "crossing_count": len(df),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    if progress:
        progress(frame_number, frame_number)
    return metadata
