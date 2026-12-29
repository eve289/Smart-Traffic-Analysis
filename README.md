# Smart Traffic Analysis · 智慧交通流量分析平台

从固定机位道路视频中统计双向车流，按车型和时间段查看结果，并通过带计数线的原片复核误差。

**Python 3.11** · **Ultralytics YOLO26** · **ByteTrack / BoT-SORT** · **OpenCV** · **Streamlit**

## 界面演示

![城市高架上的 ROI 检测、车辆跟踪与车型分布](docs/images/roi-tracking.webp)

**自动分析**　青色框划定检测区域，绿色框标出车辆及跟踪 ID，红点是判断过线的参考点。左侧播放器停在首帧，右侧柱状图汇总了整段视频。图中为调整计数线前的试验，系统共计 33 辆。

![城市道路带线原片与人工复核面板](docs/images/manual-review.webp)

**人工复核**　调整计数线后，播放只叠加黄线的原片，分别记录两个方向的过线车辆。本次人工记录为正向 25 辆、反向 23 辆。图中展示汇总录入方式，V2.4 也支持按方向分别录入四种车型。

## 计数效果

下表来自两个短视频的人工复核，城市道路采用调整计数线后的运行结果。城市道路样本参与过调参，结果仅描述这两次运行。

| 视频 | 方向 | 人工计数 | 系统计数 | 净差（系统减人工） | 相对误差 |
|---|---|---:|---:|---:|---:|
| 高速公路 highway_01 | 向下 / 向上 | 16 / 13 | 16 / 13 | 0 / 0 | 0% / 0% |
| 城市道路 urban_01 | 正向 / 反向 | 25 / 23 | 25 / 20 | 0 / −3 | 0% / 13.04% |

城市道路片段共 23.33 秒，人工统计 48 辆，系统统计 45 辆，总数相对误差为 **6.25%**。按方向拆分后可以看到，净差集中在反向车道。画面中存在护栏遮挡，是否导致漏计仍需逐车核对。总数相等也可能存在漏计与重复计数相互抵消的情况。

## 如何从视频得到统计结果

1. **检测与跟踪**　上传本地视频，或从 `data/input/` 选择视频。可在整帧或矩形 ROI 中检测车辆，再将局部坐标还原到原画面。
2. **配置计数线**　正面机位可选水平线，斜向道路可设置一至两条任意角度线段。使用检测框底边中心作为计数点，同一跟踪 ID 最多记一次。
3. **检查过线事件**　任意角度模式仅统计穿过有限线段的轨迹。面向 A → B，从左侧穿到右侧为正向，交换端点会交换方向。首帧压线本身不触发计数。
4. **复核与导出**　在「人工计数评估」播放只带黄线的原片，按两个方向分别录入汽车、卡车、公交车和摩托车。保存后查看自动汇总、分项误差及实验对比 CSV。

## 快速开始

在项目根目录执行以下 PowerShell 命令。首次安装和下载权重需要联网。已有环境可直接激活，按需跳过创建和安装步骤。

```powershell
conda create -n yolo_vehicle python=3.11 -y
conda activate yolo_vehicle
python -m pip install -r requirements.txt
python -c "from ultralytics import YOLO; YOLO('yolo26n.pt')"
python main.py
```

打开 [本地分析页面](http://127.0.0.1:8502)。模型文件可放在项目根目录或 `models/`。首次运行可选择 YOLO26n、ByteTrack 原版和全画面检测。请使用有权处理的视频。

## 实验设置

| 配置 | 高速公路 | 城市道路 |
|---|---|---|
| 模型 / 输入尺寸 | YOLO26n / 640 | YOLO26s / 960 |
| 置信度 / 跟踪器 | 0.25 / ByteTrack 原版 | 0.25 / ByteTrack 原版 |
| 检测区域 | 全画面 | X 15%–75%，Y 30%–96% |
| L1 | (24, 75) → (53, 75) | (36, 43) → (40, 59) |
| L2 | (57, 75) → (87, 75) | (40, 60) → (46, 89) |

坐标以原画面宽高百分比表示，原点位于左上角。两个场景的配置和视频均有差异，无法据此单独判断 ROI 或模型大小的贡献。相对误差按绝对差除以人工数计算，人工为零时留空。

## 代码与输出

| 路径 | 用途 |
|---|---|
| [dashboard/app.py](dashboard/app.py) | 页面入口、视频预览与实验对比 |
| [src/traffic_pipeline.py](src/traffic_pipeline.py) | 检测、跟踪、过线去重和车型投票 |
| [src/counting_geometry.py](src/counting_geometry.py) | 线段求交与方向判断 |
| [src/roi_geometry.py](src/roi_geometry.py) | 裁剪区域校验与坐标还原 |
| [src/tracking_diagnostics.py](src/tracking_diagnostics.py) | 检测和轨迹诊断 |
| [src/count_evaluation.py](src/count_evaluation.py) | 人工标注、交叉统计和误差计算 |
| [tests/](tests/) | 几何、预览、模拟推理及评估测试 |

每次分析在 `outputs/web_runs/` 下生成独立任务目录。可用 `crossing_events.csv` 追踪过线事件，用 `run_metadata.json` 核对运行参数。人工复核另存为 `manual_counts_v24.json`。旧汇总记录缺少方向与车型明细时，人工分项留空。

## 测试

```powershell
python -m unittest discover -s tests -v
```

V2.4 在开发环境中通过 57 项测试。测试包含模拟推理和视频编码，实际道路表现需使用独立视频复核。

## 参考项目

本项目使用 [Ultralytics](https://github.com/ultralytics/ultralytics) 提供的车辆检测和跟踪能力，在此基础上实现计数线几何处理、ROI 坐标还原、轨迹诊断与人工评估。第三方代码与权重的使用遵循各自许可。
