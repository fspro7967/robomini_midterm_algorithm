"""任务一：能量机关灯效识别（"待激活" / "已激活"）。

灯效规则（robomini_sim RobominiSim.cc::ApplyLights，一手证据）：
每块靶板上有 4 段短灯条组成"十字"（径向 2 段 + 切向 2 段，每段 41×20 mm，中心距靶心 47.5 mm）。

==========  ==========================  =================================
状态         亮起的灯条                   图像特征
==========  ==========================  =================================
未选中 off    无                           只有黑色靶板
待激活 pending 4 段全亮                     完整十字（两对互相垂直的共线灯条）
已激活 active  仅切向 2 段                   一对共线灯条（中间有缺口）
==========  ==========================  =================================

流水线::

    BGR 图 ──通道差+亮度阈值──▶ 二值图 ──轮廓+minAreaRect──▶ 灯条候选（形状过滤）
          ──两两配对（共线、等长、间距≈2.32×灯条长）──▶ "灯条对"
          ──共心且互相垂直的两对合并──▶ 待激活靶（十字）；落单的一对 ──▶ 已激活靶

用"成组几何"而不是单个色块判别，地面的蓝/红色引导线、天空等都不会形成合法的灯条对，
误检天然被滤掉。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

from . import config

PENDING = "pending"
ACTIVE = "active"

#: 灯条中心距 / 灯条长度 的理论比值：95 / 41
PAIR_GAP_RATIO = 2.0 * config.BAR_OFFSET / config.BAR_LENGTH


@dataclass
class LightBar:
    """一段灯条（旋转矩形）。"""

    center: np.ndarray        # (2,) 像素
    direction: np.ndarray     # (2,) 长边方向单位向量
    length: float             # 长边像素长
    width: float              # 短边像素长
    area: float               # 轮廓面积
    contour: np.ndarray = field(repr=False, default=None)

    def endpoints(self) -> np.ndarray:
        half = 0.5 * self.length * self.direction
        return np.stack([self.center - half, self.center + half])


@dataclass
class RuneTarget:
    """一块被识别出的靶。"""

    state: str                       # PENDING / ACTIVE
    center: np.ndarray               # (2,) 靶心像素坐标
    bars: List[LightBar]
    #: PnP 用的 2D-3D 对应点（仅 pending 有）；物体系见 geometry.PLATE_MODEL 说明
    image_points: Optional[np.ndarray] = None
    object_points: Optional[np.ndarray] = None
    #: 已激活靶的切向（灯条方向），像素系单位向量
    tangent: Optional[np.ndarray] = None
    #: 灯条平均像素长度（尺度）
    scale: float = 0.0


@dataclass
class DetectorParams:
    color: str = "blue"           # 识别哪一方的灯：blue / red
    diff_thresh: int = 90         # 主通道 − 对立通道 的最小差值
    bright_thresh: int = 150      # 主通道最小亮度
    min_area: float = 12.0        # 灯条最小面积（px）
    max_length: float = 200.0     # 灯条最大长度（px），滤掉地面长线
    min_aspect: float = 1.25      # 长/宽 下限（理论 2.05）
    max_aspect: float = 5.0
    min_fill: float = 0.5         # 轮廓面积 / 外接旋转矩形面积
    gap_ratio_tol: float = 0.35   # 配对间距比的相对容差
    length_ratio_max: float = 1.7 # 配对两灯条长度比上限
    collinear_sin: float = 0.28   # 共线判据：方向与连线夹角的 sin 上限（≈16°）
    perp_cos: float = 0.35        # 垂直判据：两对方向夹角的 |cos| 上限（≈70°~110°）
    center_tol: float = 0.45      # 两对中心重合容差（相对灯条长度）


class RuneDetector:
    """能量机关灯效识别器（纯 OpenCV，不依赖 ROS）。"""

    def __init__(self, params: Optional[DetectorParams] = None):
        self.p = params or DetectorParams()
        self.last_mask: Optional[np.ndarray] = None

    # ------------------------------------------------------------ 1. 颜色分割
    def segment(self, bgr: np.ndarray) -> np.ndarray:
        b, _, r = cv2.split(bgr)
        if self.p.color == "blue":
            main, other = b, r
        else:
            main, other = r, b
        diff = cv2.subtract(main, other)            # 饱和减法，负数截为 0
        mask = ((diff > self.p.diff_thresh) & (main > self.p.bright_thresh)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        self.last_mask = mask
        return mask

    # ------------------------------------------------------------ 2. 灯条提取
    def find_bars(self, mask: np.ndarray) -> List[LightBar]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bars = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.p.min_area:
                continue
            (cx, cy), (w, h), ang = cv2.minAreaRect(cnt)
            length, width = (w, h) if w >= h else (h, w)
            if width < 1.0 or length > self.p.max_length:
                continue
            aspect = length / width
            if not (self.p.min_aspect <= aspect <= self.p.max_aspect):
                continue
            if area / (w * h) < self.p.min_fill:
                continue
            theta = math.radians(ang if w >= h else ang + 90.0)
            direction = np.array([math.cos(theta), math.sin(theta)])
            bars.append(LightBar(np.array([cx, cy]), direction, length, width, area, cnt))
        return bars

    # ------------------------------------------------------------ 3. 配对
    def _pair_score(self, a: LightBar, b: LightBar) -> Optional[float]:
        """两段灯条是否构成"同一靶上的共线一对"；是则返回误差分数（越小越好）。"""
        p = self.p
        lmax, lmin = max(a.length, b.length), min(a.length, b.length)
        if lmax / lmin > p.length_ratio_max:
            return None
        d = b.center - a.center
        dist = float(np.linalg.norm(d))
        lm = 0.5 * (a.length + b.length)
        ratio = dist / lm
        if abs(ratio / PAIR_GAP_RATIO - 1.0) > p.gap_ratio_tol:
            return None
        u = d / dist
        sa = abs(a.direction[0] * u[1] - a.direction[1] * u[0])
        sb = abs(b.direction[0] * u[1] - b.direction[1] * u[0])
        if sa > p.collinear_sin or sb > p.collinear_sin:
            return None
        return abs(ratio / PAIR_GAP_RATIO - 1.0) + sa + sb

    def pair_bars(self, bars: List[LightBar]):
        cands = []
        for i in range(len(bars)):
            for j in range(i + 1, len(bars)):
                s = self._pair_score(bars[i], bars[j])
                if s is not None:
                    cands.append((s, i, j))
        cands.sort()
        used, pairs = set(), []
        for _, i, j in cands:  # 贪心：误差小的先配
            if i in used or j in used:
                continue
            used.update((i, j))
            pairs.append((i, j))
        singles = [k for k in range(len(bars)) if k not in used]
        return pairs, singles

    # ------------------------------------------------------------ 4. 成靶 + 判别
    def detect(self, bgr: np.ndarray) -> List[RuneTarget]:
        mask = self.segment(bgr)
        bars = self.find_bars(mask)
        pairs, singles = self.pair_bars(bars)
        p = self.p

        info = []
        for i, j in pairs:
            a, b = bars[i], bars[j]
            c = 0.5 * (a.center + b.center)
            d = b.center - a.center
            u = d / np.linalg.norm(d)
            info.append((c, u, 0.5 * (a.length + b.length), [a, b]))

        targets: List[RuneTarget] = []
        used = set()
        # 4a. 两对共心且互相垂直 → 待激活（十字）
        for m in range(len(info)):
            if m in used:
                continue
            best = None
            for n in range(m + 1, len(info)):
                if n in used:
                    continue
                cm, um, lm, _ = info[m]
                cn, un, ln, _ = info[n]
                scale = 0.5 * (lm + ln)
                if np.linalg.norm(cm - cn) > p.center_tol * scale:
                    continue
                if abs(float(um @ un)) > p.perp_cos:
                    continue
                err = np.linalg.norm(cm - cn) / scale + abs(float(um @ un))
                if best is None or err < best[0]:
                    best = (err, n)
            if best is not None:
                n = best[1]
                used.update((m, n))
                cm, _, lm, bm = info[m]
                cn, _, ln, bn = info[n]
                targets.append(self._make_pending(0.5 * (cm + cn), bm + bn, 0.5 * (lm + ln)))

        # 4b. 落单的一对：若附近还有一段垂直的单灯条（十字缺一段，如被遮挡）→ 仍算待激活；否则已激活
        free_singles = set(singles)
        for m in range(len(info)):
            if m in used:
                continue
            c, u, lm, bm = info[m]
            extra = None
            for k in list(free_singles):
                s = bars[k]
                off = s.center - c
                dist = np.linalg.norm(off)
                if abs(dist / (lm * PAIR_GAP_RATIO / 2.0) - 1.0) > p.gap_ratio_tol:
                    continue
                if abs(float(u @ (off / dist))) > p.perp_cos or abs(float(u @ s.direction)) > p.perp_cos:
                    continue
                extra = k
                break
            if extra is not None:
                free_singles.discard(extra)
                targets.append(self._make_pending(c, bm + [bars[extra]], lm))
            else:
                targets.append(RuneTarget(ACTIVE, c, bm, tangent=u, scale=lm))
        return targets

    # ------------------------------------------------------------ PnP 点对
    @staticmethod
    def _make_pending(center: np.ndarray, bars: List[LightBar], scale: float) -> RuneTarget:
        """为待激活靶构造 2D-3D 对应点。

        十字是 4 重对称的，所以以第一段灯条为参考，其余灯条按与它的夹角四舍五入到 90° 的倍数编号，
        物体系里第 k 段灯条位于 k·90° 方向。这样无论从哪段开始编号，解出来的位姿只差绕法线的
        90°×k 旋转 —— 靶心位置和法线完全一致，后续算法也只用到这两者（见 predictor 的轴心投票）。
        物体系：x 右、y 下、z 指向靶板背面（与相机光学系同向，便于 IPPE 收敛到正确解）。
        """
        ang0 = None
        img_pts, obj_pts = [], []
        for bar in bars:
            off = bar.center - center
            ang = math.atan2(off[1], off[0])
            if ang0 is None:
                ang0 = ang
            k = int(round((ang - ang0) / (math.pi / 2.0))) % 4
            phi = k * math.pi / 2.0
            radial = np.array([math.cos(phi), math.sin(phi), 0.0])
            e = bar.endpoints()
            # 离靶心近的端点对应 27 mm，远的对应 68 mm
            if np.linalg.norm(e[0] - center) > np.linalg.norm(e[1] - center):
                e = e[::-1]
            img_pts += [e[0], e[1]]
            obj_pts += [radial * config.BAR_INNER, radial * config.BAR_OUTER]
        return RuneTarget(PENDING, center, bars,
                          image_points=np.array(img_pts, dtype=np.float64),
                          object_points=np.array(obj_pts, dtype=np.float64),
                          scale=scale)


# ---------------------------------------------------------------- 可视化
COLOR_PENDING = (0, 255, 255)   # 黄
COLOR_ACTIVE = (0, 255, 0)      # 绿


def draw_targets(img: np.ndarray, targets: List[RuneTarget], show_bars: bool = True) -> np.ndarray:
    """在图像上标注识别结果（就地修改并返回）。"""
    for t in targets:
        color = COLOR_PENDING if t.state == PENDING else COLOR_ACTIVE
        if show_bars:
            for bar in t.bars:
                box = cv2.boxPoints((tuple(bar.center), (bar.length, bar.width),
                                     math.degrees(math.atan2(bar.direction[1], bar.direction[0]))))
                cv2.drawContours(img, [np.intp(box)], 0, color, 2)
        c = tuple(int(v) for v in t.center)
        r = int(max(12, t.scale * 2.4))  # 约等于靶板半径（97.5/41 ≈ 2.4 倍灯条长）
        cv2.circle(img, c, r, color, 2)
        cv2.drawMarker(img, c, color, cv2.MARKER_CROSS, 14, 2)
        label = "PENDING" if t.state == PENDING else "ACTIVE"
        cv2.putText(img, label, (c[0] - r, c[1] - r - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(img, label, (c[0] - r, c[1] - r - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    n_p = sum(t.state == PENDING for t in targets)
    n_a = sum(t.state == ACTIVE for t in targets)
    cv2.putText(img, f"pending: {n_p}  active: {n_a}", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(img, f"pending: {n_p}  active: {n_a}", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img
