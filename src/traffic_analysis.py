from pathlib import Path
import math

import cv2
import pandas as pd
import matplotlib.pyplot as plt


# 1. 配置文件路径
PROJECT_ROOT = Path(__file__).resolve().parents[1]

EVENTS_PATH = PROJECT_ROOT / "outputs" / "counting" / "crossing_events.csv"

VIDEO_PATH = PROJECT_ROOT / "outputs" / "counting" / "counted_video.mp4"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 每隔10秒统计一次交通流量
INTERVAL = 10


def main():

    # 2. 读取车辆过线数据
    df = pd.read_csv(EVENTS_PATH)

    print("车辆过线记录：")
    print(df.head())

    # 检查是否有重复ID
    duplicate_count = df["track_id"].duplicated().sum()

    print("\n重复跟踪ID数量：", duplicate_count)

    # 3. 获取视频时长
    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("无法打开结果视频")

    fps = cap.get(cv2.CAP_PROP_FPS)

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cap.release()

    if fps <= 0 or frame_count <= 0:
        raise RuntimeError("无法获取视频信息")

    duration = frame_count / fps

    print("视频时长：", round(duration, 2), "秒")

    # 4. 车型统计
    vehicle_types = ["car", "truck", "bus", "motorcycle"]

    class_counts = (
        df["class_name"]
        .value_counts()
        .reindex(vehicle_types, fill_value=0)
    )

    print("\n车辆分类统计：")
    print(class_counts)

    # 5. 方向统计
    direction_counts = (
        df["direction"]
        .value_counts()
        .reindex(["向下", "向上"], fill_value=0)
    )

    print("\n车辆方向统计：")
    print(direction_counts)

    # 6. 时间分段
    df["segment"] = (
        (df["frame"] - 1) / fps / INTERVAL
    ).astype(int)

    segment_count = math.ceil(duration / INTERVAL)

    flow_counts = (
        df.groupby("segment")
        .size()
        .reindex(range(segment_count), fill_value=0)
    )

    flow_df = pd.DataFrame({
        "start_seconds": flow_counts.index * INTERVAL,
        "vehicle_count": flow_counts.values
    })

    flow_df["end_seconds"] = (
        flow_df["start_seconds"] + INTERVAL
    ).clip(upper=duration)

    print("\n分时段交通流量：")
    print(flow_df)

    # 7. 导出CSV
    class_counts.to_csv(
        OUTPUT_DIR / "class_statistics.csv",
        header=["count"],
        encoding="utf-8-sig"
    )

    direction_counts.to_csv(
        OUTPUT_DIR / "direction_statistics.csv",
        header=["count"],
        encoding="utf-8-sig"
    )

    flow_df.to_csv(
        OUTPUT_DIR / "traffic_flow.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 8. 绘制车型分布柱状图
    plt.figure(figsize=(8, 5))

    bars = plt.bar(
        class_counts.index,
        class_counts.values,
        color=["#3498db", "#e67e22", "#2ecc71", "#9b59b6"]
    )

    plt.bar_label(bars)

    plt.title("Vehicle Type Distribution")
    plt.xlabel("Vehicle Type")
    plt.ylabel("Number of Vehicles")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "vehicle_distribution.png",
        dpi=200
    )

    plt.close()

    # 9. 绘制交通流量折线图
    plt.figure(figsize=(10, 5))

    plt.plot(
        flow_df["start_seconds"],
        flow_df["vehicle_count"],
        marker="o",
        color="#3498db",
        linewidth=2
    )

    plt.title("Traffic Flow Over Time")
    plt.xlabel("Interval Start Time (s)")
    plt.ylabel("Vehicles per Interval")
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "traffic_flow.png",
        dpi=200
    )

    plt.close()

    # 10. 输出分析结果
    print("\n========== 数据分析完成 ==========")

    print("车辆总数：", len(df))

    print("车型统计总数：", class_counts.sum())

    print("方向统计总数：", direction_counts.sum())

    print("分时段统计总数：", flow_counts.sum())

    print("结果保存位置：", OUTPUT_DIR)


if __name__ == "__main__":
    main()