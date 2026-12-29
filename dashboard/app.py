"""智慧交通流量分析平台：上传分析与历史实验展示。"""

from pathlib import Path
import math
import hashlib
import subprocess
import json
import shutil
import sys
import tempfile
from datetime import datetime
from uuid import uuid4

import cv2
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from traffic_pipeline import CountingConfig, analyze_video, draw_counting_lines, draw_roi_boundary

RUN_ROOT = ROOT / "outputs" / "web_runs"
MANUAL_PREVIEW_ROOT = ROOT / "outputs" / "manual_preview"
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}
VERSIONS = {
    "V1.1 · 多帧加权投票": ROOT / "outputs" / "counting_v2",
    "V1.0 · 单帧分类": ROOT / "outputs" / "counting",
}
TYPES = {"car": "汽车", "truck": "卡车", "bus": "公交车", "motorcycle": "摩托车"}
TRACKER_LABELS = {
    "bytetrack_default": "ByteTrack · 原版（对照组）",
    "bytetrack_sensitive": "ByteTrack · 灵敏配置（实验）",
    "botsort_default": "BoT-SORT · 默认配置（实验）",
}
MODEL_NAMES = ("yolo26n.pt", "yolo26s.pt", "yolo26m.pt")
DIRECTIONS = ["向下", "向上", "正向", "反向"]


def read_events(path):
    """读取并检查过线记录。"""
    df = pd.read_csv(path, encoding="utf-8-sig")
    required = {"frame", "track_id", "class_name", "direction"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"缺少字段：{', '.join(sorted(missing))}")
    df["frame"] = pd.to_numeric(df["frame"], errors="raise")
    if df["frame"].isna().any() or (df["frame"] < 1).any():
        raise ValueError("帧编号不正确")
    if not df["class_name"].isin(TYPES).all():
        raise ValueError("存在未定义的车型")
    if not df["direction"].isin(DIRECTIONS).all():
        raise ValueError("存在未定义的行驶方向")
    return df


def video_info(path):
    """读取输出视频帧率、帧数和时长。"""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("无法打开结果视频")
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0 or frames <= 0:
            raise ValueError("无法读取有效的视频帧率或帧数")
        return fps, frames, frames / fps
    finally:
        cap.release()


def calculate_flow(df, fps, frames, interval):
    """按实际视频时间分组，保留没有车辆通过的区间。"""
    if (df["frame"] > frames).any():
        raise ValueError("过线记录帧编号超过结果视频的总帧数")
    duration = frames / fps
    segment = (((df["frame"] - 1) / fps) // interval).astype(int)
    count = math.ceil(duration / interval)
    counts = segment.value_counts().reindex(range(count), fill_value=0)
    starts = [i * interval for i in range(count)]
    return pd.DataFrame({
        "区间起点（秒）": starts,
        "区间终点（秒）": [round(min(s + interval, duration), 2) for s in starts],
        "过线车辆数": counts.to_numpy(),
    })


def summarize(df):
    return df["class_name"].value_counts().reindex(list(TYPES), fill_value=0)


def make_browser_video(source, target):
    """将 OpenCV 输出视频转换成浏览器兼容的 H.264 MP4。"""
    import imageio_ffmpeg

    temp = target.with_name(target.stem + "_temp.mp4")
    try:
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                "-i", str(source), "-an", "-c:v", "libx264",
                "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-movflags", "+faststart", str(temp),
            ],
            check=True, capture_output=True, text=True,
        )
        temp.replace(target)
    finally:
        if temp.exists():
            temp.unlink()


def manual_preview_target(uploaded, local_path, config):
    """源视频内容和计数线位置相同才复用预览；模型参数不影响纯线预览。"""
    config.validate()
    digest = hashlib.sha256()
    if uploaded is not None:
        digest.update(uploaded.getbuffer())
    else:
        with local_path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    if config.line_mode == "horizontal":
        # 保留旧版缓存键，避免重复生成已存在的水平线预览。
        geometry = {
            "renderer": "manual-preview-v1",
            "y": config.line_y_ratio,
            "left": config.left_x_range,
            "right": config.right_x_range,
        }
    else:
        geometry = {"renderer": "custom-preview-v1", "lines": config.custom_lines}
    digest.update(json.dumps(geometry, sort_keys=True).encode("utf-8"))
    return MANUAL_PREVIEW_ROOT / ("lines_" + digest.hexdigest()[:24] + ".mp4")


def manual_line_filter(config):
    """保持原始视频分辨率，按归一化比例绘制与检测线相同的水平位置。"""
    config.validate()
    filters = []
    for start, end in (config.left_x_range, config.right_x_range):
        a = f"{start:.8f}"
        b = f"{end:.8f}"
        y = f"{config.line_y_ratio:.8f}"
        filters.append(
            f"drawbox=x=trunc(iw*{a}):y=trunc(ih*{y})-1:"
            f"w=trunc(iw*{b})-trunc(iw*{a})+1:"
            "h=3:color=yellow:t=fill"
        )
    # 兼容奇数尺寸的MP4；先画线再补齐，避免改变计数线坐标。
    filters.append("pad=ceil(iw/2)*2:ceil(ih/2)*2")
    return ",".join(filters)


def create_line_overlay(source, config, overlay_path):
    """以原始帧尺寸画透明图层，避免对人工预览运行检测。"""
    import numpy as np

    height, width = first_frame(source).shape[:2]
    overlay = draw_counting_lines(np.zeros((height, width, 4), dtype=np.uint8), config)
    ok, encoded = cv2.imencode(".png", overlay)
    if not ok:
        raise ValueError("无法生成透明计数线图层")
    overlay_path.write_bytes(encoded.tobytes())


def make_manual_preview(source, target, config, ffmpeg_exe=None):
    """纯视频转码，只画两条线，不运行YOLO或跟踪器。"""
    if ffmpeg_exe is None:
        try:
            import imageio_ffmpeg
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            ffmpeg_exe = shutil.which("ffmpeg")
            if not ffmpeg_exe:
                raise ImportError("缺少 FFmpeg，请运行 python -m pip install imageio-ffmpeg")

    config.validate()
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.stem + "_" + uuid4().hex + "_temp.mp4")
    try:
        command = [str(ffmpeg_exe), "-nostdin", "-y", "-loglevel", "error",
                   "-i", str(source)]
        with tempfile.TemporaryDirectory() as directory:
            if config.line_mode == "horizontal":
                command += ["-map", "0:v:0", "-vf", manual_line_filter(config)]
            else:
                # 透明 PNG 上仅绘制计数线和端点标记，FFmpeg 将其覆盖到每帧。
                # 和第一帧预览、检测结果使用同一个 draw_counting_lines 函数。
                overlay_path = Path(directory) / "lines.png"
                create_line_overlay(source, config, overlay_path)
                command += [
                    "-i", str(overlay_path), "-filter_complex_threads", "1",
                    "-filter_complex",
                    "[0:v:0][1:v:0]overlay=0:0:repeatlast=1,pad=ceil(iw/2)*2:ceil(ih/2)*2[v]",
                    "-map", "[v]",
                ]
            command += [
                "-an", "-sn", "-dn", "-c:v", "libx264",
                "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                "-fps_mode", "passthrough", "-movflags", "+faststart", str(temp),
            ]
            subprocess.run(command, check=True, capture_output=True, text=True)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def show_manual_preview(uploaded, local_path, config):
    """提供与当前检测线配置绑定的人工统计视频。"""
    st.markdown("**人工统计视频**")
    st.caption("只绘制黄色计数线，不运行 YOLO、不显示识别结果。请先独立完成人工统计。")
    try:
        target = manual_preview_target(uploaded, local_path, config)
        cached = target.is_file() and target.stat().st_size > 0
        if not cached and st.button("生成带计数线的视频", key="generate_manual_preview"):
            with st.spinner("正在绘制计数线并转换为浏览器兼容视频，请稍候……"):
                if uploaded is not None:
                    # 临时文件必须先关闭再交给FFmpeg（Windows兼容）。
                    with tempfile.TemporaryDirectory() as directory:
                        source = Path(directory) / ("source" + Path(uploaded.name).suffix.lower())
                        source.write_bytes(uploaded.getbuffer())
                        make_manual_preview(source, target, config)
                else:
                    make_manual_preview(local_path, target, config)
            cached = target.is_file() and target.stat().st_size > 0
        if cached:
            st.video(str(target))
            st.caption("可暂停、拖动进度，或使用播放器菜单调整播放速度。调整检测线后需生成对应的新预览。")
            st.download_button(
                "下载带计数线的视频", target.read_bytes(),
                file_name=Path((uploaded.name if uploaded is not None else local_path.name)).stem + "_lines.mp4",
                mime="video/mp4", key="download_manual_preview",
            )
            st.caption(f"本地保存：{target.relative_to(ROOT)}")
    except ImportError:
        st.error("缺少 imageio-ffmpeg。请在 yolo_vehicle 环境中运行 python -m pip install imageio-ffmpeg")
    except (OSError, ValueError, cv2.error, subprocess.CalledProcessError) as exc:
        st.error(f"生成带线视频失败：{exc}")
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            st.code(exc.stderr[-2500:])



def count_chart(df, x, y):
    """固定零基线和整数刻度，避免零流量或图形缩放造成误判。"""
    import altair as alt

    upper = max(1, math.ceil(float(df[y].max()) * 1.1)) if not df.empty else 1
    chart = alt.Chart(df).mark_bar().encode(
        x=alt.X(x, type="ordinal", sort=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(y, type="quantitative", scale=alt.Scale(domain=[0, upper]),
                axis=alt.Axis(tickMinStep=1, format="d")),
        tooltip=[x, y],
    )
    st.altair_chart(chart, width="stretch")


def show_diagnostics(folder):
    path = folder / "frame_diagnostics.csv"
    if not path.is_file():
        return
    with st.expander("检测与跟踪诊断"):
        try:
            frames = pd.read_csv(path, encoding="utf-8-sig")
            tracks = pd.read_csv(folder / "track_summary.csv", encoding="utf-8-sig")
            a, b, c = st.columns(3)
            a.metric("检测框累计数", int(frames["detection_count"].sum()))
            b.metric("带 ID 框累计数", int(frames["tracked_count"].sum()))
            c.metric("不同跟踪 ID 数", len(tracks))
            st.caption("累计框数是逐帧观测次数，不是车辆数。检测结果在置信度过滤和 NMS 之后、跟踪之前采集。框数差仅是诊断线索，不能等同漏计车辆数。")
            st.line_chart(frames, x="time_seconds", y=["detection_count", "tracked_count"])
            st.caption("跟踪 ID 生命周期：空缺帧数仅计算首次与末次观测之间；ID 数也不等同真实车辆数。")
            st.dataframe(tracks, width="stretch")
            for name, label in (
                ("detections.csv", "下载跟踪前检测框 CSV"),
                ("tracked_boxes.csv", "下载带 ID 跟踪框 CSV"),
                ("frame_diagnostics.csv", "下载逐帧诊断 CSV"),
                ("track_summary.csv", "下载 ID 生命周期 CSV"),
                ("tracker_config.yaml", "下载实际跟踪器 YAML"),
            ):
                file = folder / name
                if file.is_file():
                    st.download_button(label, file.read_bytes(), file_name=name,
                                       mime="text/csv" if name.endswith(".csv") else "text/plain",
                                       key="diagnostic_" + name)
        except (OSError, ValueError, KeyError) as exc:
            st.warning(f"诊断文件读取失败：{exc}")


def show_result(folder, interval, historical=False):
    events_path = folder / "crossing_events.csv"
    video_path = folder / "counted_video.mp4"
    summary_path = folder / "vehicle_statistics.csv"

    if not events_path.is_file() or not video_path.is_file():
        st.error(f"缺少实验输出：{folder}")
        st.info("请先运行对应版本的车辆计数程序。")
        st.stop()

    try:
        df = read_events(events_path)
        fps, frames, duration = video_info(video_path)
        flow = calculate_flow(df, fps, frames, interval)
    except (ValueError, OSError, pd.errors.ParserError) as error:
        st.error(str(error))
        st.stop()

    types = summarize(df)
    direction = df["direction"].value_counts().reindex(DIRECTIONS, fill_value=0)

    # 支持旧版结果、新版水平结果以及新版任意角度结果（包括零车辆）。
    custom = df["direction"].isin(["正向", "反向"]).any()
    try:
        info = json.loads((folder / "run_metadata.json").read_text(encoding="utf-8"))
        custom = custom or info.get("config", {}).get("line_mode") == "custom"
    except (OSError, ValueError, AttributeError):
        pass
    a, b, c, d = st.columns(4)
    a.metric("过线车辆总数", len(df))
    if custom:
        b.metric("正向过线", int(direction["正向"]))
        c.metric("反向过线", int(direction["反向"]))
        st.caption("按各条线的 A→B 端点顺序：正向从负侧到正侧，反向相反。")
    else:
        b.metric("向下行驶", int(direction["向下"]))
        c.metric("向上行驶", int(direction["向上"]))
    d.metric("视频时长", f"{duration:.2f} s")

    duplicate_count = int(df["track_id"].duplicated().sum())
    if duplicate_count:
        st.warning(f"过线记录含 {duplicate_count} 个重复跟踪 ID，请检查。")

    left, right = st.columns([1.5, 1])
    with left:
        st.subheader("检测结果视频")
        preview_path = folder / "browser_preview.mp4"
        fresh = preview_path.exists() and preview_path.stat().st_mtime >= video_path.stat().st_mtime
        if fresh:
            st.video(str(preview_path))
        else:
            if st.button("生成浏览器兼容的预览", type="primary"):
                try:
                    with st.spinner("正在转换视频（无需重新进行目标检测）..."):
                        make_browser_video(video_path, preview_path)
                    st.video(str(preview_path))
                except ImportError:
                    st.warning("缺少 imageio-ffmpeg，请先运行 python -m pip install imageio-ffmpeg")
                except (OSError, subprocess.CalledProcessError) as error:
                    st.warning(f"预览转换失败，可下载原始结果视频。{error}")
            else:
                # 先展示真实输出视频的第一帧，不伪造预览画面。
                cap = cv2.VideoCapture(str(video_path))
                try:
                    ok, frame = cap.read()
                    if ok:
                        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption="结果视频第一帧")
                finally:
                    cap.release()
        st.caption(f"{frames} 帧 · {fps:.2f} FPS（源视频帧率，不是处理速度）")
        # 优先下载已转码的 H.264 视频；原始 mp4v 保留在任务目录。
        download_path = preview_path if fresh else video_path
        if not fresh and preview_path.is_file() and preview_path.stat().st_mtime >= video_path.stat().st_mtime:
            download_path = preview_path
        st.download_button("下载结果视频", download_path.read_bytes(),
                           file_name=download_path.name, mime="video/mp4")
        st.caption(f"本地结果目录：{folder}")

    with right:
        st.subheader("车型分布")
        chart = pd.DataFrame({"车辆数": types.to_numpy()}, index=[TYPES[x] for x in types.index])
        count_chart(chart.rename_axis("车型").reset_index(), "车型", "车辆数")
        import count_evaluation as ev
        dirs = ("正向","反向") if custom else ("向下","向上")
        groups = df.groupby(["direction","class_name"]).size()
        counts = {ev.cell(d, v): int(groups.get((d, code), 0))
                  for d in dirs for code, v in ev.CLASSES.items()}
        st.dataframe(pd.DataFrame(ev.matrix(dirs, counts)), hide_index=True, width="stretch")

    st.subheader(f"分时段交通流量 · 每 {interval} 秒")
    count_chart(flow, "区间起点（秒）", "过线车辆数")
    st.caption("最后一个区间可能不足设定时长；柱高表示该区间实际过线次数，而非统一时长流率。")

    if historical:
        detail_tab, compare_tab = st.tabs(["过线事件明细", "V1.0 / V1.1 对比"])
        with detail_tab:
            show_details(df, flow, events_path, summary_path)
        with compare_tab:
            show_comparison()
    else:
        st.subheader("过线事件明细")
        show_details(df, flow, events_path, summary_path)
        show_diagnostics(folder)


def show_details(df, flow, events_path, summary_path):
    display = df.copy()
    display["class_name"] = display["class_name"].map(TYPES)
    if "crossing_class" in display:
        display["crossing_class"] = display["crossing_class"].map(TYPES)
    st.dataframe(display, width="stretch")
    c1, c2, c3 = st.columns(3)
    c1.download_button("下载过线明细 CSV", events_path.read_bytes(),
                       file_name="crossing_events.csv", mime="text/csv")
    c2.download_button("下载分时段流量 CSV", flow.to_csv(index=False).encode("utf-8-sig"),
                       file_name="traffic_flow.csv", mime="text/csv")
    if summary_path.is_file():
        c3.download_button("下载车型汇总 CSV", summary_path.read_bytes(),
                           file_name="vehicle_statistics.csv", mime="text/csv")



def show_comparison():
    comparison = {}
    for label, directory in VERSIONS.items():
        try:
            other = read_events(directory / "crossing_events.csv")
            counts = summarize(other)
            directions = other["direction"].value_counts()
            comparison[label] = {
                **{TYPES[name]: int(counts[name]) for name in TYPES},
                "向下": int(directions.get("向下", 0)),
                "向上": int(directions.get("向上", 0)),
                "合计": len(other),
            }
        except (ValueError, OSError, pd.errors.ParserError):
            st.warning(f"{label} 的记录尚无法读取")
    if comparison:
        st.dataframe(pd.DataFrame(comparison), width="stretch")
    st.caption("仅在两版本使用同一输入视频与计数线时，才能公平比较结果。")



def first_frame(path):
    cap = cv2.VideoCapture(str(path))
    try:
        ok, frame = cap.read()
        if not ok:
            raise ValueError("无法读取视频第一帧")
        return frame
    finally:
        cap.release()


def preview_upload(uploaded):
    # Windows中先关闭临时写入句柄，OpenCV才能重新打开该文件。
    suffix = Path(uploaded.name).suffix.lower()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(uploaded.getbuffer())
        path = Path(tmp.name)
    try:
        return first_frame(path)
    finally:
        path.unlink(missing_ok=True)


def upload_analysis(interval):
    st.subheader("新视频分析")
    input_folder = ROOT / "data" / "input"
    source = st.radio("视频来源", ["选择项目内视频", "上传本地视频"], horizontal=True)
    uploaded = None
    local_path = None
    if source == "上传本地视频":
        uploaded = st.file_uploader("选择道路视频", type=["mp4", "avi", "mov", "mkv"])
        ready = uploaded is not None
        original_name = Path(uploaded.name).name if ready else ""
    else:
        videos = sorted(
            (p for p in input_folder.glob("*") if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES),
            key=lambda p: p.name.lower(),
        )
        ready = bool(videos)
        original_name = ""
        if ready:
            local_path = st.selectbox("选择项目内视频（data/input）", videos, format_func=lambda p: p.name)
            original_name = local_path.name
            st.caption(f"读取本地项目文件：{original_name}，无需重新上传。")
        else:
            st.warning(f"{input_folder} 中没有可用视频，请选择上传本地视频。")

    st.markdown("**检测配置**")
    # 不自动下载权重，避免启动网页时触发网络请求。
    weights = {name: next((p for p in (ROOT / name, ROOT / "models" / name) if p.is_file()), None)
               for name in MODEL_NAMES}
    c1, c2 = st.columns(2)
    model_name = c1.selectbox("检测模型", MODEL_NAMES,
                              format_func=lambda name: name + ("（未安装）" if weights[name] is None else ""))
    model = weights[model_name]
    tracker_profile = c2.selectbox("跟踪策略", list(TRACKER_LABELS),
                                    format_func=TRACKER_LABELS.get)
    if tracker_profile == "bytetrack_sensitive":
        st.caption("实验配置允许较低分数建立及维持轨迹，延长丢失轨迹缓冲；可能引入误检或错误关联。")
    with st.expander("诊断与视频显示", expanded=False):
        diagnostics = st.checkbox("保存检测与跟踪诊断日志", value=True)
        show_detection_boxes = st.checkbox("叠加橙色检测框（跟踪前）",
                                            value=False, disabled=not diagnostics) and diagnostics
        show_statistics_panel = st.checkbox("显示视频左上角统计面板", value=True)
        st.caption("绿色框及红色底边中心点用于跟踪和计数；橙框仅表示检测，不参与计数。诊断不会额外运行一遍 YOLO。")
    options = dict(tracker_profile=tracker_profile, diagnostics=diagnostics,
                   show_detection_boxes=show_detection_boxes,
                   show_statistics_panel=show_statistics_panel)
    c1, c2 = st.columns(2)
    confidence = c1.slider("检测置信度", 0.10, 0.90, 0.25, 0.05)
    image_size = c2.selectbox("模型输入尺寸", [416, 640, 960, 1280], index=1)
    region = st.radio("检测区域", ["全画面检测", "ROI 局部裁剪检测"], horizontal=True)
    roi_enabled = region == "ROI 局部裁剪检测"
    options["roi_enabled"] = roi_enabled
    if roi_enabled:
        c1, c2 = st.columns(2)
        roi_x = c1.slider("ROI 横向范围（画面宽度 %）", 0, 100, (10, 98))
        roi_y = c2.slider("ROI 纵向范围（画面高度 %）", 0, 100, (25, 98))
        options.update(roi_x_range=tuple(x/100 for x in roi_x),
                       roi_y_range=tuple(y/100 for y in roi_y))
        st.caption("青色矩形是实际送入模型的区域，区域外不检测。请完整包含所有黄色计数线，并在车辆驶入、驶出方向留足跟踪空间。计数线仍按原画面百分比设置。")
    mode = st.radio("计数线模式", ["水平计数线", "任意角度计数线"], horizontal=True)
    if mode == "水平计数线":
        line_y = st.slider("检测线垂直位置（画面高度 %）", 5, 95, 62)
        c1, c2 = st.columns(2)
        left_x = c1.slider("左侧检测线横向范围（%）", 0, 100, (15, 44))
        right_x = c2.slider("右侧检测线横向范围（%）", 0, 100, (58, 96))
        config = CountingConfig(
            confidence=confidence, image_size=image_size, line_y_ratio=line_y/100,
            left_x_range=tuple(x/100 for x in left_x),
            right_x_range=tuple(x/100 for x in right_x), **options,
        )
    else:
        st.caption("X 从左到右、Y 从上到下，均为画面的百分比。调整 A、B 坐标即可旋转、移动和改变线段长度。")
        line_count = st.selectbox("计数线数量", [1, 2])
        custom_lines = []
        defaults = ((15, 62, 44, 62), (58, 62, 96, 62))
        for i in range(line_count):
            st.markdown(f"**计数线 {i + 1}（L{i + 1}）**")
            c1, c2, c3, c4 = st.columns(4)
            ax, ay, bx, by = defaults[i]
            ax = c1.slider("A · X (%)", 0, 100, ax, key=f"line_{i}_ax")
            ay = c2.slider("A · Y (%)", 0, 100, ay, key=f"line_{i}_ay")
            bx = c3.slider("B · X (%)", 0, 100, bx, key=f"line_{i}_bx")
            by = c4.slider("B · Y (%)", 0, 100, by, key=f"line_{i}_by")
            custom_lines.append(((ax/100, ay/100), (bx/100, by/100)))
        config = CountingConfig(
            confidence=confidence, image_size=image_size,
            line_mode="custom", custom_lines=tuple(custom_lines), **options,
        )
        st.caption("面向 A→B，正向从线的左侧穿到右侧，反向相反。每个跟踪 ID 最多计数一次（跨两条线也不重复计数）。")
    valid = True
    try:
        config.validate()
    except ValueError as exc:
        st.error(str(exc))
        valid = False

    if ready and valid:
        with st.expander("检查检测线预览", expanded=True):
            try:
                frame = preview_upload(uploaded) if uploaded is not None else first_frame(local_path)
                height, width = frame.shape[:2]
                roi = config.pixel_roi(width, height)
                if roi is not None:
                    draw_roi_boundary(frame, roi)
                    st.caption(f"原始帧：{width} × {height}；ROI 裁剪：{roi.width} × {roi.height} 像素（模型预处理前）。")
                frame = draw_counting_lines(frame, config)
                st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width="stretch",
                         caption=("黄色线：计数范围；青色框：ROI 检测区域。"
                                  if roi_enabled else "黄色线为实际计数范围。请根据视频车道位置调整参数。"))
            except (OSError, ValueError, cv2.error) as exc:
                st.error(f"预览读取失败：{exc}")
                valid = False

    if ready and valid:
        show_manual_preview(uploaded, local_path, config)
        if roi_enabled:
            st.caption("人工计数视频仍保留完整画面与原计数线，不受 ROI 设置影响。")

    st.caption("默认线位置仅为示例，请在预览中核对。建议使用固定摄像机；任意角度线仅统计选定道路断面的过线车辆，不代表整个交叉口流量。")
    if model is None:
        st.warning(f"未找到 {model_name}。请将官方权重放到项目根目录或 models/ 后重试。")
        valid = False

    if st.button("开始车辆检测与流量分析", type="primary", disabled=not (ready and valid)):
        job = RUN_ROOT / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8])
        job.mkdir(parents=True, exist_ok=False)
        suffix = Path(original_name).suffix.lower()
        input_path = job / ("input" + suffix)
        bar = st.progress(0.0, text="正在初始化模型...")

        def update(done, total):
            if total > 0:
                bar.progress(min(1.0, done/total), text=f"已处理 {done} / {total} 帧")
            else:
                bar.progress(0.0, text=f"已处理 {done} 帧")

        try:
            if uploaded is not None:
                input_path.write_bytes(uploaded.getbuffer())
            else:
                shutil.copyfile(local_path, input_path)

            info = analyze_video(input_path, job, model, config, progress=update)
            info["original_name"] = original_name
            (job / "run_metadata.json").write_text(
                json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            bar.progress(1.0, text="视频分析完成")
            st.success("检测与统计已完成，结果已单独保存。")
            try:
                with st.spinner("正在生成浏览器兼容视频..."):
                    make_browser_video(job / "counted_video.mp4", job / "browser_preview.mp4")
            except (ImportError, OSError, subprocess.CalledProcessError) as exc:
                st.warning(f"浏览器视频转换失败，仍可下载原始结果视频。{exc}")
        except Exception as exc:
            st.error("本次分析未完成，请根据错误信息排查。")
            st.exception(exc)
            st.caption(f"本次任务目录：{job}")

    # 只展示已写入完整结果的任务；重启 Streamlit 后仍能查看。
    runs = sorted(
        [path.parent for path in RUN_ROOT.glob("*/run_metadata.json")
         if (path.parent / "counted_video.mp4").is_file()
         and (path.parent / "crossing_events.csv").is_file()],
        key=lambda path: path.name, reverse=True,
    )
    if runs:
        st.divider()
        st.subheader("已保存的分析结果")

        def job_label(path):
            try:
                details = json.loads((path / "run_metadata.json").read_text(encoding="utf-8"))
                return f"{path.name} · {details.get('original_name', details.get('input_name', '视频'))}"
            except (OSError, ValueError):
                return path.name

        job = st.selectbox("选择历史分析任务", runs, format_func=job_label,
                           key=f"saved_runs_{runs[0].name}")
        try:
            info = json.loads((job / "run_metadata.json").read_text(encoding="utf-8"))
            st.caption(f"文件：{info.get('original_name', info.get('input_name'))} · 设备：{info['device']} · "
                       f"模型：{info.get('model', '未知')} · 跟踪：{info.get('tracker_profile', info.get('tracker', '未知'))} · "
                       f"处理用时：{info['processing_seconds']:.2f} 秒 · "
                       f"处理速度：{info['processing_fps']:.2f} 帧/秒（不含模型加载与转码）")
            region_info = info.get("detection_region")
            if region_info and region_info.get("mode") == "roi_crop":
                st.caption(f"检测区域：ROI 局部裁剪 · 原始帧 {region_info['source_width']} × {region_info['source_height']} · "
                           f"裁剪 {region_info['inference_width']} × {region_info['inference_height']} 像素")
            else:
                st.caption("检测区域：全画面")
            with st.expander("查看本次运行参数"):
                st.json(info)
                st.download_button("下载实验参数 JSON", (job / "run_metadata.json").read_bytes(),
                                   file_name="run_metadata.json", mime="application/json")
            if info["input_reported_frames"] > 0 and info["processed_frames"] < info["input_reported_frames"]:
                st.warning("实际解码帧数小于视频报告的帧数，请检查源视频是否完整。")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            st.warning(f"无法读取运行参数：{exc}")
        show_result(job, interval, historical=False)


def review_geometry(info):
    """只恢复原画面计数线，避免旧任务的模型或跟踪参数影响预览。"""
    cfg = info["config"]
    if cfg.get("line_mode", "horizontal") == "custom":
        result = CountingConfig(line_mode="custom", custom_lines=cfg["custom_lines"])
    else:
        result = CountingConfig(line_y_ratio=cfg["line_y_ratio"],
                                left_x_range=tuple(cfg["left_x_range"]),
                                right_x_range=tuple(cfg["right_x_range"]))
    result.validate()
    return result


def review_source(job, info):
    # 仅选择任务自身的 input.*，不把检测结果当成原片。
    name = info.get("input_name", "")
    if name and Path(name).name == name and Path(name).suffix.lower() in VIDEO_SUFFIXES:
        candidate = job / name
        if candidate.stem == "input" and candidate.is_file() and candidate.stat().st_size:
            return candidate
    choices = [p for p in job.glob("input.*") if p.suffix.lower() in VIDEO_SUFFIXES
               and p.is_file() and p.stat().st_size]
    return choices[0] if len(choices) == 1 else None


def verify_review_source(source, info):
    fps, frames, _ = video_info(source)
    if frames != int(info["processed_frames"]):
        raise ValueError(f"所选视频有 {frames} 帧，原任务为 {info['processed_frames']} 帧，请核对原片。")
    if info.get("source_fps") and not math.isclose(fps, float(info["source_fps"]), abs_tol=.02):
        raise ValueError("视频帧率与原任务不一致，请选择对应的原片。")
    region = info.get("detection_region") or {}
    if region.get("source_width") and region.get("source_height"):
        if first_frame(source).shape[:2] != (region["source_height"], region["source_width"]):
            raise ValueError("画面尺寸与原任务不一致。")


def prepare_review(source, info):
    cfg = review_geometry(info)
    verify_review_source(source, info)
    target = manual_preview_target(None, source, cfg)
    if not target.is_file() or not target.stat().st_size:
        make_manual_preview(source, target, cfg)
    return target


def review_video(job, info, prefix):
    source = review_source(job, info)
    errors = (ValueError, OSError, ImportError, subprocess.CalledProcessError,
              cv2.error, KeyError, TypeError)
    if source is not None:
        try:
            with st.spinner("正在准备带线原片…"):
                target = prepare_review(source, info)
            st.video(str(target))
            return True
        except errors as exc:
            st.warning(f"原片预览未成功。{exc}")
    else:
        st.warning("任务目录缺少原片。请选择同一段原始视频，避免使用带检测框的结果视频。")
    replacement = st.file_uploader("补选原片（仅用于本次预览）",
                                   type=["mp4","mov","avi","mkv"], key=prefix+"original")
    if replacement is None:
        return False
    try:
        suffix = Path(replacement.name).suffix.lower()
        if suffix not in VIDEO_SUFFIXES:
            raise ValueError("请选择支持的视频格式")
        with tempfile.TemporaryDirectory() as tmp, st.spinner("正在核对原片并绘制计数线…"):
            local = Path(tmp) / ("source" + suffix)
            local.write_bytes(replacement.getbuffer())
            target = prepare_review(local, info)
        st.video(str(target))
        st.caption("请核实场景和时间段，帧数与帧率相同的文件也可能是不同视频。")
        return True
    except errors as exc:
        st.error(f"无法使用这段视频。{exc}")
        return False


def review_form(run, prev, prefix):
    import count_evaluation as ev
    detailed = set(prev) == set(ev.cells(run))
    if detailed:
        mode = "分方向车型"
    else:
        mode = st.radio("统计方式", ["分方向车型", "汇总录入"],
                        index=1 if prev else 0, horizontal=True, key=prefix+"mode")
    if prev and not detailed and mode == "分方向车型":
        st.info("旧记录只保存了汇总，请按原片重新拆分。保存后将更新旧记录。")
        st.write(prev)
    with st.form("review_" + prefix + mode, enter_to_submit=False):
        manual = {}
        if mode == "分方向车型":
            for name in ev.CLASSES.values():
                for col, direction in zip(st.columns(2), run["directions"]):
                    key = ev.cell(direction, name)
                    manual[key] = col.number_input(key, min_value=0, value=prev.get(key, 0),
                                                    step=1, key=prefix+key)
            st.caption("无车填 0。保存时自动汇总，切换任务或方式前请先保存。")
            if prev and not detailed:
                confirm = st.checkbox("确认已核对分项并更新旧汇总", key=prefix+"confirm")
            else:
                confirm = True
        else:
            confirm = True
            for col, name in zip(st.columns(2), run["directions"]):
                manual[name] = col.number_input(name, min_value=0, value=prev.get(name,0),
                                                step=1, key=prefix+name)
            st.caption("车型选填。若填写，请填齐四项，无车填 0。")
            names = list(ev.CLASSES.values())
            for start in (0,2):
                for col,name in zip(st.columns(2),names[start:start+2]):
                    manual[name] = col.number_input(name, min_value=0, value=prev.get(name),
                                                    step=1, key=prefix+name)
        submit = st.form_submit_button("保存并查看误差", type="primary")
    if submit and not confirm:
        st.warning("请先确认分项已核对，旧记录未改动。")
    elif submit:
        if mode == "分方向车型" and None in manual.values():
            st.warning("请填齐八项，无车填 0。")
            return None
        return {k:v for k,v in manual.items() if v is not None}
    return None


def evaluation_page():
    import count_evaluation as ev
    st.subheader("人工计数评估")
    jobs = sorted((p.parent for p in RUN_ROOT.glob("*/run_metadata.json")
                   if (p.parent / "crossing_events.csv").is_file()), reverse=True)
    if not jobs:
        st.info("先在「上传与自动分析」完成一次分析，已有 web_runs 任务也可直接使用。")
        return
    labels, saved, errors = {}, {}, []
    for folder in jobs:
        try:
            info = json.loads((folder / "run_metadata.json").read_text(encoding="utf-8-sig"))
            labels[folder] = f"{info.get('original_name', '视频')} · {folder.name}"
            if (folder / ev.ANNOTATION).exists():
                item = ev.load_run(folder)
                saved[folder] = ev.summary(item, ev.read_saved(item))
        except (ValueError, KeyError, OSError, TypeError, AttributeError) as exc:
            errors.append(f"{folder.name} · {exc}")
    if errors:
        with st.expander("需核对的历史任务"):
            for err in errors:
                st.warning(err)
    job = st.selectbox("选择已完成的任务",jobs,format_func=lambda p: labels.get(p,p.name))
    try:
        run = ev.load_run(job)
        prev = ev.read_saved(run) or {}
    except (ValueError, KeyError, OSError, TypeError, AttributeError) as exc:
        st.error(f"无法评估此任务，请检查原始文件。{exc}")
    else:
        d = run["details"]
        st.write(f"计数线（原画面百分比）  {d['计数线 (%)']}")
        st.caption(f"{d['区域']} · {d['模型']} · 输入尺寸 {d['尺寸']} · 置信度 {d['置信度']} · {d['跟踪策略']}")
        prefix = job.name + run["fingerprint"]
        info = json.loads((job / "run_metadata.json").read_text(encoding="utf-8-sig"))
        left, right = st.columns([1.85,1])
        with left:
            ready = review_video(job,info,prefix)
            if ready:
                st.caption("仅显示原画面与黄色计数线。以车框底边中心为准，每车只计一次。可暂停或拖动进度条。")
        with right:
            if run["directions"] == ("正向","反向"):
                st.caption("面向 A → B，车辆从左侧穿到右侧计正向，反之计反向。")
            manual = review_form(run,prev,prefix) if ready else None
            if not ready:
                st.info("原片就绪后可以录入。已保存的记录仍可查看。")
        submitted = False
        if manual is not None:
            try:
                ev.save(run,manual)
                saved[job] = ev.summary(run,manual)
                prev = manual
                submitted = True
                st.success("人工计数已保存。")
            except (ValueError,OSError) as exc:
                st.error(str(exc))
        if prev and (submitted or st.button("查看已保存的误差",key=prefix+"reveal")):
            a, b = st.columns(2)
            a.markdown("**人工统计**")
            if set(prev) == set(ev.cells(run)):
                a.dataframe(pd.DataFrame(ev.matrix(run["directions"],prev)),hide_index=True,width="stretch")
            else:
                a.caption("仅有汇总，无法确定各方向的车型分布。")
            b.markdown("**系统统计**")
            b.dataframe(pd.DataFrame(ev.matrix(run["directions"],run["counts"])),hide_index=True,width="stretch")
            st.caption("差值为系统减人工。人工为 0 时，相对误差显示为 —。")
            table = pd.DataFrame(ev.compare(run,prev))
            table["相对误差 (%)"] = table["相对误差 (%)"].map(
                lambda x: "—" if pd.isna(x) else f"{x:.2f}")
            st.dataframe(table,hide_index=True,width="stretch")
    st.divider()
    if not st.checkbox("查看已保存的实验对比与 CSV",key="compare_"+job.name):
        return
    st.subheader("已保存的实验对比")
    if not saved:
        st.caption("保存第一条人工记录后即可对比和下载。")
        return
    options = sorted(saved,reverse=True)
    chosen = st.multiselect("选择要对比的任务",options,default=options,format_func=labels.get)
    if not chosen:
        return
    rows = [saved[p] for p in chosen]
    avg = ev.video_mae(rows)
    if avg is None:
        st.info("存在同名视频，可对比各组参数。计算多视频 MAE 时请每个视频只选一次。")
    else:
        st.metric(f"总数平均绝对误差（{len(rows)} 个视频）",f"{avg:.2f} 辆")
    columns = ["视频","总数 · 人工","总数 · 系统","总数 · 绝对误差","总数 · 相对误差 (%)","处理 FPS","区域","模型","尺寸","置信度","跟踪策略","计数线 (%)","任务"]
    st.dataframe(pd.DataFrame(rows)[columns],hide_index=True,width="stretch")
    with st.expander("分方向车型误差"):
        breakdown = []
        for row in rows:
            for direction in ("向下","向上","正向","反向"):
                for vehicle in ev.CLASSES.values():
                    key = ev.cell(direction,vehicle)
                    if key+" · 系统" in row:
                        breakdown.append({"视频":row["视频"],"任务":row["任务"],"方向":direction,
                                          "车型":vehicle, **{k:row.get(key+" · "+k)
                                          for k in ("人工","系统","差值","绝对误差","相对误差 (%)")}})
        st.caption("未核对的分项留空，人工为零时不计算相对误差。")
        st.dataframe(pd.DataFrame(breakdown),hide_index=True,width="stretch")
    st.download_button("下载对比 CSV（含方向与车型交叉统计）",ev.export_csv(rows),
                       file_name="traffic_evaluation.csv",mime="text/csv")


def main():
    st.set_page_config(page_title="智慧交通流量分析", page_icon="🚗", layout="wide")
    st.title("智慧交通流量分析平台")
    st.caption("V2.4 · 带线视频人工评估 · ROI 局部裁剪检测 · 任意角度计数 · 可选 YOLO26 模型与跟踪策略 · 检测诊断")
    with st.sidebar:
        st.header("分析配置")
        mode = st.radio("功能", ["上传与自动分析", "人工计数评估", "历史实验对比"])
        interval = st.selectbox("流量统计间隔（秒）", [5, 10, 15, 30], index=1)
        if mode == "历史实验对比":
            version = st.selectbox("选择实验版本", list(VERSIONS))
    if mode == "上传与自动分析":
        upload_analysis(interval)
    elif mode == "人工计数评估":
        evaluation_page()
    else:
        show_result(VERSIONS[version], interval, historical=True)


if __name__ == "__main__":
    main()
