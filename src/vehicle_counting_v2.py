from pathlib import Path
from collections import Counter, defaultdict

import cv2
import torch
import pandas as pd
from ultralytics import YOLO


# 1. 路径配置
PROJECT_ROOT = Path(__file__).resolve().parents[1]

VIDEO_PATH = PROJECT_ROOT / "data" / "input" / "vehicles.mp4"
MODEL_PATH = PROJECT_ROOT / "yolo26n.pt"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "counting_v2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_VIDEO = OUTPUT_DIR / "counted_video.mp4"


# 2. 参数配置
VEHICLE_CLASSES = [2, 3, 5, 7]

CONFIDENCE = 0.25

LINE_Y_RATIO = 0.62

LEFT_X_RANGE = (0.15, 0.44)
RIGHT_X_RANGE = (0.58, 0.96)


# 3. 判断道路区域
def get_road_segment(center_x, width):

    ratio = center_x / width

    if LEFT_X_RANGE[0] <= ratio <= LEFT_X_RANGE[1]:
        return "左侧道路"

    if RIGHT_X_RANGE[0] <= ratio <= RIGHT_X_RANGE[1]:
        return "右侧道路"

    return None


# 4. 根据累计得分确定车型
def get_final_class(votes):

    return votes.most_common(1)[0][0]


def main():

    # 5. 加载模型
    device = 0 if torch.cuda.is_available() else "cpu"

    model = YOLO(str(MODEL_PATH))

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("视频打开失败")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        fps = 25

    line_y = int(height * LINE_Y_RATIO)

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("输出视频创建失败")

    # 6. 数据结构
    last_states = {}

    counted_ids = set()

    direction_counts = Counter()

    # 记录每辆车的车型累计得分
    class_votes = defaultdict(Counter)

    # 记录每辆车被观察到的次数
    observation_counts = Counter()

    events = []

    frame_count = 0

    print("开始优化版车辆计数...")

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame_count += 1

            result = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=VEHICLE_CLASSES,
                conf=CONFIDENCE,
                imgsz=640,
                device=device,
                verbose=False
            )[0]

            annotated_frame = frame.copy()

            boxes = result.boxes

            if boxes is not None and boxes.id is not None:

                coordinates = boxes.xyxy.cpu().tolist()
                track_ids = boxes.id.int().cpu().tolist()
                class_ids = boxes.cls.int().cpu().tolist()
                confidences = boxes.conf.cpu().tolist()

                for box, track_id, class_id, confidence in zip(
                    coordinates,
                    track_ids,
                    class_ids,
                    confidences
                ):

                    x1, y1, x2, y2 = box

                    center_x = (x1 + x2) / 2
                    center_y = y2

                    class_name = result.names[class_id]

                    # 核心改进：累加不同车型的置信度
                    class_votes[track_id][class_name] += confidence

                    observation_counts[track_id] += 1

                    voted_class = get_final_class(
                        class_votes[track_id]
                    )

                    # 判断道路和过线位置
                    road = get_road_segment(center_x, width)

                    current_side = (
                        "上方" if center_y < line_y else "下方"
                    )

                    if track_id in last_states:

                        previous_side, previous_road = (
                            last_states[track_id]
                        )

                        crossed = (
                            previous_side != current_side
                            and previous_road == road
                            and road is not None
                        )

                        if crossed and track_id not in counted_ids:

                            direction = (
                                "向下"
                                if current_side == "下方"
                                else "向上"
                            )

                            counted_ids.add(track_id)

                            direction_counts[direction] += 1

                            events.append({
                                "frame": frame_count,
                                "time_seconds": round(
                                    frame_count / fps, 2
                                ),
                                "track_id": track_id,
                                "crossing_class": class_name,
                                "road_segment": road,
                                "direction": direction,
                                "confidence": round(confidence, 4)
                            })

                    last_states[track_id] = (
                        current_side,
                        road
                    )

                    # 绘制车辆检测框和投票后的车型
                    cv2.rectangle(
                        annotated_frame,
                        (int(x1), int(y1)),
                        (int(x2), int(y2)),
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        annotated_frame,
                        f"ID:{track_id} {voted_class}",
                        (int(x1), max(25, int(y1) - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                    # 绘制用于判断过线的底边中心点
                    cv2.circle(
                        annotated_frame,
                        (int(center_x), int(center_y)),
                        5,
                        (0, 0, 255),
                        -1
                    )

            # 7. 绘制检测线
            for x_range in [LEFT_X_RANGE, RIGHT_X_RANGE]:

                cv2.line(
                    annotated_frame,
                    (int(width * x_range[0]), line_y),
                    (int(width * x_range[1]), line_y),
                    (0, 255, 255),
                    3
                )

            # 根据当前累计投票结果统计车型
            class_counts = Counter(
                get_final_class(class_votes[track_id])
                for track_id in counted_ids
            )

            # 8. 绘制统计信息
            statistics = [
                f"Total: {len(counted_ids)}",
                f"Down: {direction_counts['向下']}",
                f"Up: {direction_counts['向上']}",
                f"Car: {class_counts['car']}",
                f"Truck: {class_counts['truck']}",
                f"Bus: {class_counts['bus']}",
                f"Motorcycle: {class_counts['motorcycle']}"
            ]

            cv2.rectangle(
                annotated_frame,
                (10, 10),
                (300, 270),
                (30, 30, 30),
                -1
            )

            for i, text in enumerate(statistics):

                cv2.putText(
                    annotated_frame,
                    text,
                    (25, 45 + i * 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2
                )

            writer.write(annotated_frame)

            if frame_count % 30 == 0:

                print(
                    f"已处理：{frame_count}/{total_frames} 帧"
                )

    finally:

        cap.release()
        writer.release()

    # 9. 视频处理完成后，确定每辆车的最终车型
    for event in events:

        track_id = event["track_id"]

        votes = class_votes[track_id]

        final_class = get_final_class(votes)

        event["class_name"] = final_class

        event["observation_count"] = (
            observation_counts[track_id]
        )

        # 最高类别得分占全部累计得分的比例
        event["vote_share"] = round(
            votes[final_class] / sum(votes.values()),
            4
        )

    columns = [
        "frame",
        "time_seconds",
        "track_id",
        "crossing_class",
        "class_name",
        "road_segment",
        "direction",
        "confidence",
        "observation_count",
        "vote_share"
    ]

    events_df = pd.DataFrame(events, columns=columns)

    events_df.to_csv(
        OUTPUT_DIR / "crossing_events.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary_df = (
        events_df
        .groupby(["road_segment", "direction", "class_name"])
        .size()
        .reset_index(name="count")
    )

    summary_df.to_csv(
        OUTPUT_DIR / "vehicle_statistics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 10. 输出最终结果
    print("\n========== 优化版计数结果 ==========")

    print("车辆总数：", len(events_df))

    print("向下：", direction_counts["向下"])
    print("向上：", direction_counts["向上"])

    print("\n最终车型统计：")

    print(
        events_df["class_name"]
        .value_counts()
        .reindex(
            ["car", "truck", "bus", "motorcycle"],
            fill_value=0
        )
    )

    changed = (
        events_df["crossing_class"] != events_df["class_name"]
    ).sum()

    print("\n经过多帧投票修正的车型记录数：", changed)

    print("结果保存位置：", OUTPUT_DIR)


if __name__ == "__main__":
    main()