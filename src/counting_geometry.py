"""有限线段过线判定；不依赖 YOLO、OpenCV 或 Streamlit。"""

from dataclasses import dataclass
from typing import Optional
import math

EPSILON = 1e-7


def signed_side(a, b, p):
    """点到有向直线的带符号距离（像素），正侧为 A→B 的画面右侧。"""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    if length == 0:
        raise ValueError("计数线端点不能重合")
    return (dx * (p[1] - a[1]) - dy * (p[0] - a[0])) / length


def projection(a, b, p):
    """点在线方向上的投影比例：0 为 A，1 为 B。"""
    dx, dy = b[0] - a[0], b[1] - a[1]
    return ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)


@dataclass
class LineCrossingState:
    """单个车辆 ID 对单条线的状态；停在直线上不立即计数。"""

    previous: Optional[tuple] = None
    last_side: int = 0
    touched_segment: bool = False

    def observe(self, a, b, p):
        """返回 (本次轨迹交点比例, 行驶方向)，无有效过线则返回 None。"""
        distance = signed_side(a, b, p)
        side = 1 if distance > EPSILON else -1 if distance < -EPSILON else 0
        crossing = None

        if self.previous is not None:
            previous_distance = signed_side(a, b, self.previous)
            if side == 0 and self.last_side:
                # 点在线上：暂不算过线，等它离开直线后才能确定方向。
                u = projection(a, b, p)
                if abs(previous_distance) <= EPSILON:
                    # 车辆沿直线移动时，检查其接触的范围是否碰到有限线段。
                    old_u = projection(a, b, self.previous)
                    hit = min(u, old_u) <= 1 + EPSILON and max(u, old_u) >= -EPSILON
                else:
                    hit = -EPSILON <= u <= 1 + EPSILON
                self.touched_segment = self.touched_segment or hit

            elif side and self.last_side and side != self.last_side:
                if abs(previous_distance) <= EPSILON:
                    # 曾经接触有效线段，随后从另一侧离开。
                    if self.touched_segment:
                        crossing = (0.0, "正向" if side > 0 else "反向")
                else:
                    # 两次观测位于直线异侧，用线性插值求交点。
                    t = previous_distance / (previous_distance - distance)
                    intersection = (
                        self.previous[0] + t * (p[0] - self.previous[0]),
                        self.previous[1] + t * (p[1] - self.previous[1]),
                    )
                    u = projection(a, b, intersection)
                    if -EPSILON <= u <= 1 + EPSILON:
                        crossing = (t, "正向" if side > 0 else "反向")

        if side:
            self.last_side = side
            self.touched_segment = False
        self.previous = p
        return crossing
