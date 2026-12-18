# ==========================================
# 项目：智慧交通车辆检测与流量分析系统
# 模块：视频车辆检测与跟踪
# 技术：YOLO26n + ByteTrack + OpenCV
# ==========================================

from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


# 1. 获取项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# 2. 设置输入视频
VIDEO_PATH = (
    PROJECT_ROOT / "data" / "input" / "ground-vehicles-airport.mp4"
)


# 3. 设置模型路径
MODEL_PATH = PROJECT_ROOT / "yolo26n.pt"


# 4. 设置输出路径
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tracking"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_VIDEO = OUTPUT_DIR / "vehicle_tracking.mp4"


# 5. 车辆类别
# 2：汽车
# 3：摩托车
# 5：公交车
# 7：卡车

VEHICLE_CLASSES = [2, 3, 5, 7]


def main():

    print("=" * 50)
    print("智慧交通车辆检测与跟踪系统")
    print("=" * 50)

    # 检查视频是否存在
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(
            f"找不到视频文件：{VIDEO_PATH}"
        )

    # 检查GPU
    if torch.cuda.is_available():

        device = 0

        print(
            "使用GPU：",
            torch.cuda.get_device_name(0)
        )

    else:

        device = "cpu"

        print("使用CPU运行")

    # 加载YOLO模型
    print("\n正在加载YOLO模型...")

    model = YOLO(str(MODEL_PATH))

    print("模型加载成功！")

    # 使用OpenCV读取视频
    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("视频打开失败，请检查视频文件。")

    # 获取视频基本信息
    fps = cap.get(cv2.CAP_PROP_FPS)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        fps = 25

    print("\n视频信息：")

    print("视频帧率：", fps)

    print("视频宽度：", width)

    print("视频高度：", height)

    print("视频总帧数：", total_frames)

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
        raise RuntimeError("输出视频创建失败。")

    # 记录出现过的跟踪ID
    tracked_ids = set()

    frame_count = 0

    print("\n开始视频检测与跟踪...")

    try:

        while True:

            # 读取一帧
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
                conf=0.25,
                imgsz=640,
                device=device,
                verbose=False
            )

            result = results[0]

            # 获取当前帧中的跟踪ID
            if (
                result.boxes is not None
                and result.boxes.id is not None
            ):

                ids = result.boxes.id.int().tolist()

                tracked_ids.update(ids)

            # 绘制检测框和跟踪ID
            annotated_frame = result.plot()

            # 保存处理后的视频帧
            writer.write(annotated_frame)

            # 每处理30帧输出一次进度
            if frame_count % 30 == 0:

                print(
                    f"已处理：{frame_count}/{total_frames} 帧"
                )

    finally:

        # 释放资源
        cap.release()

        writer.release()

    print("\n========== 跟踪结果 ==========")

    print("处理视频帧数：", frame_count)

    print("观察到的不同跟踪ID数量：", len(tracked_ids))

    print("视频保存位置：", OUTPUT_VIDEO)

    print("\n视频检测与跟踪完成！")


if __name__ == "__main__":

    main()