# Smart Traffic Analysis · V2.4

基于 YOLO26、ByteTrack 和 Streamlit 的道路视频车流分析工具。支持水平线与任意角度线段、ROI 局部裁剪、轨迹诊断、带线原片复核、按方向和车型计算计数误差。

## 运行

使用 Python 3.11。在项目根目录执行以下命令。已有 yolo_vehicle 环境可跳过安装。模型权重由用户另行下载，放在根目录或 models 下。

```powershell
python -m pip install -r requirements-v24.txt
python -c "from ultralytics import YOLO; YOLO('yolo26n.pt')"
python -m streamlit run dashboard/app.py --server.address=127.0.0.1 --server.port=8502
```

访问 http://127.0.0.1:8502，上传有权使用的道路视频，调整计数线使其横跨目标车道，运行分析。历史任务保存在 outputs/web_runs。计数点为车框底边中心，同一跟踪 ID 最多计一次。按「人工计数评估」独立复核后导出 CSV。详见根目录 V2.4评估指南.md。

## 测试与局限

```powershell
python -m unittest discover -s tests -v
```

测试覆盖几何、轨迹诊断、视频预览、模拟推理及评估。总数相同仍可能发生漏计与重复计数。护栏遮挡的影响尚未逐车验证，留作后续研究。请勿将原视频、模型权重、运行目录和本机配置随源码一同发布。
