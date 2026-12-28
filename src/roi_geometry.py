"""固定矩形 ROI 的像素转换及框坐标还原，不依赖模型。"""
from dataclasses import dataclass
import math


def validate_roi_ranges(x_range, y_range):
    for axis, bounds in (("X", x_range), ("Y", y_range)):
        if len(bounds) != 2 or not all(math.isfinite(v) for v in bounds):
            raise ValueError(f"ROI {axis} 范围必须包含两个有限数值")
        a, b = bounds
        if not 0 <= a < b <= 1:
            raise ValueError(f"ROI {axis} 范围必须满足 0 ≤ 起点 < 终点 ≤ 100%")


@dataclass(frozen=True)
class PixelROI:
    """原始帧像素坐标；右、下边界不包含在裁剪范围中。"""
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self):
        return self.x1 - self.x0

    @property
    def height(self):
        return self.y1 - self.y0

    @property
    def offset(self):
        return self.x0, self.y0

    @property
    def xyxy(self):
        return [self.x0, self.y0, self.x1, self.y1]

    def contains(self, point):
        x, y = point
        return self.x0 <= x < self.x1 and self.y0 <= y < self.y1

    def crop(self, frame):
        # copy 保证连续内存，并避免推理修改用于输出的源帧。
        return frame[self.y0:self.y1, self.x0:self.x1].copy()


def make_pixel_roi(width, height, x_range, y_range, lines):
    validate_roi_ranges(x_range, y_range)
    if width <= 0 or height <= 0:
        raise ValueError("视频帧尺寸无效")
    roi = PixelROI(
        round(width*x_range[0]), round(height*y_range[0]),
        round(width*x_range[1]), round(height*y_range[1]),
    )
    if roi.width < 32 or roi.height < 32:
        raise ValueError("ROI 实际宽、高至少各 32 像素，请扩大检测范围")
    for name, a, b in lines:
        if not roi.contains(a) or not roi.contains(b):
            raise ValueError(f"ROI 必须包含{name}的完整计数线，请扩大或移动 ROI")
    return roi


def offset_boxes(boxes, offset=(0, 0)):
    """将 (ID, 类别, 分数, xyxy) 列表平移一次到原始帧坐标。"""
    dx, dy = offset
    if dx == 0 and dy == 0:
        return boxes
    return [(tid, name, score, (x1+dx, y1+dy, x2+dx, y2+dy))
            for tid, name, score, (x1, y1, x2, y2) in boxes]
