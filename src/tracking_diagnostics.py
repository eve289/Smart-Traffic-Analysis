"""检测后 / 跟踪后诊断。不改变计数逻辑，也不再次运行模型。"""
import csv
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from roi_geometry import offset_boxes

TRACKER_PROFILES = {
    "bytetrack_default": "bytetrack.yaml",
    "bytetrack_sensitive": "bytetrack_sensitive.yaml",
    "botsort_default": "botsort.yaml",
}

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
BOX_FIELDS = ["frame", "time_seconds", "class_name", "confidence",
              "x1", "y1", "x2", "y2", "anchor_x", "anchor_y"]
FRAME_FIELDS = ["frame", "time_seconds", "detection_count", "tracked_count",
                "detection_minus_tracked"]
TRACK_FIELDS = ["track_id", "first_frame", "last_frame", "observed_frames",
                "missing_frames_between", "max_missing_gap", "first_anchor_x",
                "first_anchor_y", "last_anchor_x", "last_anchor_y",
                "final_class", "counted", "crossing_frame", "road_segment", "direction"]


def tracker_argument(profile):
    filename = TRACKER_PROFILES[profile]
    if profile == "bytetrack_sensitive":
        return str(Path(__file__).resolve().parents[1] / "configs" / filename)
    return filename


def tracker_snapshot(profile, ultralytics_module, output_dir):
    """保存实际 YAML；测试桩可能没有安装路径，此时明确返回 None。"""
    filename = TRACKER_PROFILES[profile]
    if profile == "bytetrack_sensitive":
        source = Path(tracker_argument(profile))
    else:
        package_file = getattr(ultralytics_module, "__file__", None)
        if not package_file:
            return None
        source = Path(package_file).parent / "cfg" / "trackers" / filename
    if not source.is_file():
        if profile == "bytetrack_sensitive":
            raise FileNotFoundError(source)
        return None
    target = output_dir / "tracker_config.yaml"
    target.write_bytes(source.read_bytes())
    return target.name


def extract_boxes(result, tracked=False):
    """复制张量，避免后续 tracker 原地替换 results 后污染原始检测。"""
    boxes = result.boxes
    if boxes is None:
        return []
    if tracked and boxes.id is None:
        return []
    xyxy = boxes.xyxy.cpu().tolist()
    cls = boxes.cls.int().cpu().tolist()
    conf = boxes.conf.cpu().tolist()
    ids = boxes.id.int().cpu().tolist() if tracked else [None] * len(xyxy)
    return [(int(tid) if tid is not None else None, result.names[int(c)],
             float(score), tuple(float(v) for v in box))
            for tid, c, score, box in zip(ids, cls, conf, xyxy)]


def row_for(box, frame, fps):
    tid, name, conf, (x1, y1, x2, y2) = box
    return dict(frame=frame, time_seconds=round((frame-1)/fps, 3),
                class_name=name, confidence=round(conf, 5),
                x1=round(x1, 3), y1=round(y1, 3),
                x2=round(x2, 3), y2=round(y2, 3),
                anchor_x=round((x1+x2)/2, 3), anchor_y=round(y2, 3))


class DiagnosticsRecorder:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.stack = ExitStack()
        self.pending = None
        self.track_history = {}
        self.totals = Counter()

    def __enter__(self):
        try:
            self.detect_writer = self._writer("detections.csv", BOX_FIELDS)
            self.track_writer = self._writer("tracked_boxes.csv", ["track_id", *BOX_FIELDS])
            self.frame_writer = self._writer("frame_diagnostics.csv", FRAME_FIELDS)
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    def _writer(self, name, fields):
        file = self.stack.enter_context((self.directory / name).open(
            "w", newline="", encoding="utf-8-sig"))
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        return writer

    def capture(self, predictor):
        """必须早于 Ultralytics 跟踪回调；每次单帧 track 唯一快照。"""
        if self.pending is not None or len(predictor.results) != 1:
            raise RuntimeError("诊断回调非单帧或重复触发，无法可靠区分检测和跟踪")
        result = predictor.results[0]
        if result.boxes is not None and result.boxes.id is not None:
            raise RuntimeError("诊断回调已晚于跟踪回调，请关闭诊断或检查 Ultralytics 版本")
        self.pending = extract_boxes(result)

    def record(self, tracked, frame, fps, detection_offset=(0, 0)):
        """tracked 已是原帧坐标，仅平移跟踪前回调捕获的检测框。"""
        if self.pending is None:
            raise RuntimeError("未获得跟踪前的检测快照，请检查 Ultralytics 回调兼容性")
        detections, self.pending = offset_boxes(self.pending, detection_offset), None
        for box in detections:
            self.detect_writer.writerow(row_for(box, frame, fps))
        for box in tracked:
            tid = box[0]
            row = row_for(box, frame, fps)
            self.track_writer.writerow({"track_id": tid, **row})
            x, y = row["anchor_x"], row["anchor_y"]
            history = self.track_history.get(tid)
            if history is None:
                history = self.track_history[tid] = dict(
                    track_id=tid, first_frame=frame, last_frame=frame,
                    observed_frames=0, max_missing_gap=0,
                    first_anchor_x=x, first_anchor_y=y)
            history["max_missing_gap"] = max(history["max_missing_gap"],
                                              frame-history["last_frame"]-1)
            if history["observed_frames"] == 0 or frame != history["last_frame"]:
                history["observed_frames"] += 1
            history.update(last_frame=frame, last_anchor_x=x, last_anchor_y=y)
        n, m = len(detections), len(tracked)
        self.frame_writer.writerow(dict(frame=frame, time_seconds=round((frame-1)/fps, 3),
                                        detection_count=n, tracked_count=m,
                                        detection_minus_tracked=n-m))
        self.totals["frames"] += 1
        self.totals["detection_boxes"] += n
        self.totals["tracked_boxes"] += m
        self.totals["frames_with_detection_but_no_track"] += int(n > 0 and m == 0)
        return detections

    def finish(self, counter):
        writer = self._writer("track_summary.csv", TRACK_FIELDS)
        events = {e["track_id"]: e for e in counter.events}
        for tid, history in sorted(self.track_history.items()):
            event = events.get(tid, {})
            writer.writerow({
                **history,
                "missing_frames_between": history["last_frame"]-history["first_frame"]+1-history["observed_frames"],
                "final_class": counter.best_class(tid) if tid in counter.class_votes else "",
                "counted": int(tid in counter.counted_ids),
                "crossing_frame": event.get("frame", ""),
                "road_segment": event.get("road_segment", ""),
                "direction": event.get("direction", ""),
            })
        return {**self.totals, "unique_track_ids": len(self.track_history),
                "counted_track_ids": len(counter.counted_ids)}
