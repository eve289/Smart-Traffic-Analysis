# =====================================================
# 项目：智慧交通车辆检测、跟踪与流量分析系统
# 模块：车辆自动计数
# 技术：YOLO26n + ByteTrack + OpenCV + Pandas
# =====================================================

from pathlib import Path
from collections import Counter

import cv2
import torch
import pandas as pd

from ultralytics import YOLO


# ==============================
# 1. 路径配置
# ==============================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

VIDEO_PATH = PROJECT_ROOT / "data" / "input" / "vehicles.mp4"

MODEL_PATH = PROJECT_ROOT / "yolo26n.pt"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "counting"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_VIDEO = OUTPUT_DIR / "counted_video.mp4"

EVENTS_CSV = OUTPUT_DIR / "crossing_events.csv"

SUMMARY_CSV = OUTPUT_DIR / "vehicle_statistics.csv"


# ==============================
# 2. 参数配置
# ==============================

# COCO车辆类别
VEHICLE_CLASSES = [2, 3, 5, 7]

# 检测置信度
CONFIDENCE = 0.25

# 检测线在画面中的垂直位置
LINE_Y_RATIO = 0.62

# 左侧道路检测范围
LEFT_X_RANGE = (0.15, 0.44)

# 右侧道路检测范围
RIGHT_X_RANGE = (0.58, 0.96)


# ==============================
# 3. 判断车辆所在道路
# ==============================

def get_road_segment(center_x, frame_width):

    ratio = center_x / frame_width

    if LEFT_X_RANGE[0] <= ratio <= LEFT_X_RANGE[1]:

        return "左侧道路"

    elif RIGHT_X_RANGE[0] <= ratio <= RIGHT_X_RANGE[1]:

        return "右侧道路"

    return None


# ==============================
# 4. 主程序
# ==============================

def main():

    print("=" * 55)
    print("智慧交通车辆自动计数系统")
    print("=" * 55)

    # 检查视频
    if not VIDEO_PATH.exists():

        raise FileNotFoundError(
            f"找不到视频文件：{VIDEO_PATH}"
        )

    # 选择运行设备
    if torch.cuda.is_available():

        device = 0

        print(
            "GPU：",
            torch.cuda.get_device_name(0)
        )

    else:

        device = "cpu"

        print("使用CPU运行")

    # 加载YOLO模型
    print("\n正在加载YOLO模型...")

    model = YOLO(str(MODEL_PATH))

    print("模型加载成功！")

    # 打开视频
    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():

        raise RuntimeError("视频打开失败")

    # 获取视频信息
    fps = cap.get(cv2.CAP_PROP_FPS)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if fps <= 0:
        fps = 25

    # 设置检测线位置
    line_y = int(height * LINE_Y_RATIO)

    left_x1 = int(width * LEFT_X_RANGE[0])
    left_x2 = int(width * LEFT_X_RANGE[1])

    right_x1 = int(width * RIGHT_X_RANGE[0])
    right_x2 = int(width * RIGHT_X_RANGE[1])

    print("\n视频信息：")

    print("宽度：", width)
    print("高度：", height)
    print("帧率：", fps)
    print("总帧数：", total_frames)

    print("\n检测线位置：", line_y)

    # 创建视频保存对象
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():

        cap.release()

        raise RuntimeError("输出视频创建失败")

    # ==============================
    # 5. 计数数据结构
    # ==============================

    # 保存每辆车上一帧的位置状态
    last_states = {}

    # 保存已经计数的车辆ID
    counted_ids = set()

    # 不同方向的数量
    direction_counts = Counter()

    # 不同车型的数量
    class_counts = Counter()

    # 保存车辆过线记录
    events = []

    frame_count = 0

    print("\n开始车辆检测与自动计数...")

    try:

        while True:

            # 读取视频帧
            success, frame = cap.read()

            if not success:
                break

            frame_count += 1

            # YOLO + ByteTrack
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=VEHICLE_CLASSES,
                conf=CONFIDENCE,
                imgsz=640,
                device=device,
                verbose=False
            )

            result = results[0]

            # 绘制检测框
            annotated_frame = result.plot()

            # 获取跟踪信息
            boxes = result.boxes

            if (
                boxes is not None
                and boxes.id is not None
            ):

                xyxy = boxes.xyxy.cpu().numpy()

                track_ids = boxes.id.int().cpu().tolist()

                class_ids = boxes.cls.int().cpu().tolist()

                confidences = boxes.conf.cpu().tolist()

                # 遍历当前帧所有车辆
                for box, track_id, class_id, confidence in zip(
                    xyxy,
                    track_ids,
                    class_ids,
                    confidences
                ):

                    x1, y1, x2, y2 = box

                    # 使用车辆检测框底部中心作为参考点
                    center_x = (x1 + x2) / 2

                    center_y = y2

                    # 判断车辆所在道路
                    road = get_road_segment(
                        center_x,
                        width
                    )

                    # 判断车辆位于检测线哪一侧
                    if center_y < line_y:

                        current_side = "上方"

                    else:

                        current_side = "下方"

                    # 获取车辆类别
                    class_name = result.names[class_id]

                    # 判断是否存在上一帧记录
                    if track_id in last_states:

                        previous_side, previous_road = (
                            last_states[track_id]
                        )

                        # 判断车辆是否穿越检测线
                        crossed = (
                            previous_side != current_side
                            and previous_road == road
                            and road is not None
                        )

                        # 防止重复计数
                        if (
                            crossed
                            and track_id not in counted_ids
                        ):

                            if current_side == "下方":

                                direction = "向下"

                            else:

                                direction = "向上"

                            # 记录车辆ID
                            counted_ids.add(track_id)

                            # 更新方向统计
                            direction_counts[direction] += 1

                            # 更新车型统计
                            class_counts[class_name] += 1

                            # 保存过线记录
                            events.append({

                                "frame": frame_count,

                                "time_seconds": round(
                                    frame_count / fps,
                                    2
                                ),

                                "track_id": track_id,

                                "class_name": class_name,

                                "road_segment": road,

                                "direction": direction,

                                "confidence": round(
                                    confidence,
                                    4
                                )

                            })

                    # 更新车辆状态
                    last_states[track_id] = (
                        current_side,
                        road
                    )

            # ==============================
            # 6. 绘制虚拟检测线
            # ==============================

            cv2.line(
                annotated_frame,
                (left_x1, line_y),
                (left_x2, line_y),
                (0, 255, 255),
                3
            )

            cv2.line(
                annotated_frame,
                (right_x1, line_y),
                (right_x2, line_y),
                (0, 255, 255),
                3
            )

            cv2.putText(
                annotated_frame,
                "LEFT ROAD",
                (left_x1, line_y - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.putText(
                annotated_frame,
                "RIGHT ROAD",
                (right_x1, line_y - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            # ==============================
            # 7. 绘制统计信息
            # ==============================

            down_count = direction_counts["向下"]

            up_count = direction_counts["向上"]

            total_count = down_count + up_count

            cv2.putText(
                annotated_frame,
                f"Total: {total_count}",
                (25, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Down: {down_count}",
                (25, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Up: {up_count}",
                (25, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            # 显示车型数量
            y_text = 165

            for name in ["car", "truck", "bus", "motorcycle"]:

                count = class_counts[name]

                cv2.putText(
                    annotated_frame,
                    f"{name}: {count}",
                    (25, y_text),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )

                y_text += 30

            # 保存视频帧
            writer.write(annotated_frame)

            # 输出进度
            if frame_count % 30 == 0:

                print(
                    f"已处理：{frame_count}/{total_frames} 帧"
                )

    finally:

        cap.release()

        writer.release()

    # ==============================
    # 8. 导出CSV数据
    # ==============================

    columns = [
        "frame",
        "time_seconds",
        "track_id",
        "class_name",
        "road_segment",
        "direction",
        "confidence"
    ]

    events_df = pd.DataFrame(
        events,
        columns=columns
    )

    # 保存车辆过线明细
    events_df.to_csv(
        EVENTS_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    # 按道路、方向、车型统计
    if not events_df.empty:

        summary_df = (
            events_df
            .groupby(
                [
                    "road_segment",
                    "direction",
                    "class_name"
                ]
            )
            .size()
            .reset_index(name="count")
        )

    else:

        summary_df = pd.DataFrame(
            columns=[
                "road_segment",
                "direction",
                "class_name",
                "count"
            ]
        )

    summary_df.to_csv(
        SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    # ==============================
    # 9. 输出实验结果
    # ==============================

    print("\n" + "=" * 55)

    print("车辆自动计数完成！")

    print("=" * 55)

    print("处理帧数：", frame_count)

    print("向下行驶车辆：", direction_counts["向下"])

    print("向上行驶车辆：", direction_counts["向上"])

    print("车辆总数：", len(counted_ids))

    print("\n车型统计：")

    for name, count in class_counts.items():

        print(f"{name}: {count}")

    print("\n输出文件：")

    print("检测视频：", OUTPUT_VIDEO)

    print("过线记录：", EVENTS_CSV)

    print("统计结果：", SUMMARY_CSV)


if __name__ == "__main__":

    main()