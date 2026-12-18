
# ==========================================
# 项目：智慧交通车辆检测与流量分析系统
# 模块：第一阶段 - YOLO目标检测
# 功能：识别图片中的汽车、摩托车、公交车和卡车
# ==========================================

from pathlib import Path
from collections import Counter

import torch
from ultralytics import YOLO


# 1. 获取项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 2. 设置输入图片路径
IMAGE_PATH = PROJECT_ROOT / "data" / "input" / "bus.jpg"

# 3. 设置结果保存路径
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# 4. 加载YOLO模型
MODEL_NAME = "yolo26n.pt"

# COCO数据集中的车辆类别编号
# 2：汽车
# 3：摩托车
# 5：公交车
# 7：卡车
VEHICLE_CLASSES = [2, 3, 5, 7]


def main():

    print("=" * 45)
    print("智慧交通车辆检测系统")
    print("=" * 45)

    # 检查图片是否存在
    if not IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"找不到测试图片：{IMAGE_PATH}"
        )

    # 检查GPU
    if torch.cuda.is_available():
        device = 0
        print("当前使用GPU：", torch.cuda.get_device_name(0))
    else:
        device = "cpu"
        print("当前使用CPU运行")

    # 加载YOLO模型
    print("\n正在加载YOLO模型...")
    model = YOLO(MODEL_NAME)

    print("模型加载成功！")

    # 执行目标检测
    print("\n正在进行车辆检测...")

    results = model.predict(
        source=str(IMAGE_PATH),
        conf=0.25,
        classes=VEHICLE_CLASSES,
        device=device,
        save=True,
        project=str(OUTPUT_DIR),
        name="first_detection",
        exist_ok=True
    )

    # 获取检测结果
    result = results[0]

    # 统计不同类型的车辆
    counts = Counter()

    if result.boxes is not None:
        for class_id in result.boxes.cls.tolist():
            class_id = int(class_id)
            class_name = result.names[class_id]
            counts[class_name] += 1

    # 输出统计结果
    print("\n========== 检测结果 ==========")

    total = sum(counts.values())

    for name, number in counts.items():
        print(f"{name}: {number}")

    print("------------------------------")
    print("车辆总数：", total)

    print("\n检测完成！")

    print(
        "结果保存位置：",
        OUTPUT_DIR / "first_detection"
    )


if __name__ == "__main__":
    main()
