"""按 web_runs 任务保存独立的人工标注。只读原始推理结果。"""
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from uuid import uuid4

CLASSES = {"car":"汽车", "truck":"卡车", "bus":"公交车", "motorcycle":"摩托车"}
ANNOTATION = "manual_counts_v24.json"


def load_run(folder):
    folder = Path(folder)
    raw = (folder / "run_metadata.json").read_bytes()
    data = (folder / "crossing_events.csv").read_bytes()
    info = json.loads(raw.decode("utf-8-sig"))
    cfg = info["config"]
    mode = cfg.get("line_mode", "horizontal")
    if mode == "custom":
        directions = ("正向", "反向")
        lines = cfg["custom_lines"]
    elif mode == "horizontal":
        directions = ("向下", "向上")
        lines = [[[a,cfg["line_y_ratio"]],[b,cfg["line_y_ratio"]]]
                 for a,b in (cfg["left_x_range"],cfg["right_x_range"])]
    else:
        raise ValueError("未知计数模式")
    line_text = "  /  ".join(
        f"L{i} ({x*100:g}, {y*100:g}) → ({u*100:g}, {v*100:g})"
        for i,((x,y),(u,v)) in enumerate(lines,1))
    frames = int(info["processed_frames"])
    if frames < 1 or frames < (info.get("input_reported_frames") or 0):
        raise ValueError("视频帧数不完整，请核对后再评估")
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    if not {"direction","track_id","frame","class_name"} <= set(reader.fieldnames or []):
        raise ValueError("过线明细缺少必要列")
    counts, ids = Counter(), set()
    for row in reader:
        tid = int(row["track_id"])
        if tid in ids or not 1 <= int(row["frame"]) <= frames:
            raise ValueError("重复过线 ID 或帧号无效")
        ids.add(tid)
        if row["direction"] not in directions or row["class_name"] not in CLASSES:
            raise ValueError("方向或车型与配置不一致")
        counts[cell(row["direction"], CLASSES[row["class_name"]])] += 1
        counts[row["direction"]] += 1
        counts[CLASSES[row["class_name"]]] += 1
    if len(ids) != info["crossing_count"]:
        raise ValueError("运行参数与过线明细总数不一致")
    counts["总数"] = len(ids)
    roi = "全画面"
    if cfg.get("roi_enabled"):
        roi = "ROI " + " ".join(
            axis + " " + "–".join(f"{v*100:g}%" for v in cfg[key])
            for axis,key in (("X","roi_x_range"),("Y","roi_y_range")))
    details = {"视频":info.get("original_name") or info["input_name"],"任务":folder.name,
               "计数线 (%)":line_text, "区域":roi,"模型":info.get("model"),
               "尺寸":cfg.get("image_size"),"置信度":cfg.get("confidence"),
               "跟踪策略":info.get("tracker_profile",info.get("tracker")),
               "处理 FPS":info.get("processing_fps"),"处理帧数":frames}
    return dict(folder=folder, details=details, counts=counts, directions=directions,
                fingerprint=hashlib.sha256(raw+b"\0"+data).hexdigest())


def cell(direction, vehicle):
    return f"{direction} · {vehicle}"


def cells(run):
    return [cell(d, v) for v in CLASSES.values() for d in run["directions"]]


def with_totals(run, manual):
    """旧记录保留原粒度。新记录仅保存八格，汇总由程序计算。"""
    if not isinstance(manual, dict) or any(type(v) is not int or v < 0 for v in manual.values()):
        raise ValueError("数量必须是非负整数")
    if set(manual) == set(cells(run)):
        values = dict(manual)
        for d in run["directions"]:
            values[d] = sum(manual[cell(d, v)] for v in CLASSES.values())
        for v in CLASSES.values():
            values[v] = sum(manual[cell(d, v)] for d in run["directions"])
        return values
    if set(manual).intersection(cells(run)):
        raise ValueError("请填齐两个方向的四种车型，无车填 0。")
    return manual


def matrix(directions, values):
    rows = []
    for v in CLASSES.values():
        row = {d: values.get(cell(d, v), 0) for d in directions}
        rows.append({"车型": v, **row, "合计": sum(row.values())})
    rows.append({"车型": "合计", **{k: sum(r[k] for r in rows) for k in (*directions, "合计")}})
    return rows


def compare(run, manual):
    manual = with_totals(run, manual)
    directions = set(run["directions"])
    types = set(CLASSES.values())
    if set(manual) not in (directions, directions | types, directions | types | set(cells(run))):
        raise ValueError("请填写两个方向，车型请全部填写或全部留空")
    total = sum(manual[k] for k in directions)
    if types <= set(manual) and sum(manual[k] for k in types) != total:
        raise ValueError("人工车型合计与方向合计不一致")
    rows = []
    for key in ("总数", *run["directions"], *CLASSES.values(), *cells(run)):
        if key != "总数" and key not in manual:
            continue
        ref = total if key == "总数" else manual[key]
        pred = run["counts"][key]
        diff = pred - ref
        rows.append({"指标":key,"人工":ref,"系统":pred,"差值":diff,"绝对误差":abs(diff),
                     "相对误差 (%)":round(100*abs(diff)/ref, 2) if ref else None})
    return rows


def save(run, manual):
    compare(run, manual)
    path = run["folder"] / ANNOTATION
    tmp = path.with_suffix("." + uuid4().hex + ".tmp")
    try:
        tmp.write_text(json.dumps(dict(fingerprint=run["fingerprint"],manual=manual),
                                  ensure_ascii=False,indent=2), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read_saved(run):
    path = run["folder"] / ANNOTATION
    if not path.exists():
        return None
    obj = json.loads(path.read_text(encoding="utf-8"))
    if obj["fingerprint"] != run["fingerprint"]:
        raise ValueError("原任务文件已变化，旧标注需重新核验")
    compare(run,obj["manual"])
    return obj["manual"]


def summary(run, manual):
    row = dict(run["details"])
    row["标注方式"] = "分方向车型" if set(manual) == set(cells(run)) else "汇总"
    for key in cells(run):
        row[key + " · 系统"] = run["counts"].get(key, 0)
    for item in compare(run,manual):
        for field in ("人工","系统","差值","绝对误差","相对误差 (%)"):
            row[item["指标"]+" · "+field] = item[field]
    return row


def video_mae(rows):
    if not rows or len({r["视频"].casefold() for r in rows}) != len(rows):
        return None
    return mean(r["总数 · 绝对误差"] for r in rows)


def export_csv(rows):
    stream = io.StringIO(newline="")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k:("'" + v if isinstance(v,str) and v.lstrip().startswith(
            ("=","+","-","@")) else v) for k,v in row.items()})
    return stream.getvalue().encode("utf-8-sig")
