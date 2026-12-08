"""任务四：能量机关运动跟踪与预测（纯 numpy，不依赖 ROS）。

全部计算在云台基座系 G 中进行 —— G 固定在发射架底座上，机关轴心在 G 中是常量。

1. **轴心投票**：十字灯是 4 重对称的，单帧 PnP 分不清哪条臂是径向，但轴心一定是
   靶心沿板面两轴方向 ±0.35 m 的 4 个候选点之一。不同时刻 / 不同靶给出的候选点里，
   只有真轴心会重合 → 用"跨靶位置的候选点聚类"选出轴心，选出后长期保留并缓慢精修。
2. **相位展开**：靶的极角 φ = atan2(板面内 v 分量, u 分量)。换靶时 φ 会跳 72° 的整数倍，
   把相邻两帧的差值折算到 (−36°, 36°] 就得到连续的"机关转角" ψ —— 换靶不影响转速估计，
   同时 72° 倍数的跳变本身就是"换靶"信号。
3. **速度模型**：在 ψ(t) 上拟合
   * 静止：|ω| < 0.08 rad/s
   * 匀速（小能量机关）：ψ = ψ0 + ω t，最小二乘
   * 正弦（大能量机关）：spd = s·(a·sin(w t + p) + 2.090 − a)
     积分得 ψ = c0 + s·[2.090 t − a·(t + cos(w t + p)/w)]，
     对固定 (w, p) 关于 (c0, a) 是线性的 → 在 w∈[1.884, 2.0]、p∈[0, 2π) 网格上做线性最小二乘，
     取残差最小者再细化一次。用残差相对匀速模型的下降判断是否为大能量机关。
4. **预测**：Δψ = ψ_model(t + h) − ψ_model(t)，把当前待激活靶绕轴心转 Δψ 得到未来位置。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import config

STATIC = "static"
CONSTANT = "constant"
SINE = "sine"
UNKNOWN = "unknown"

SECTOR = config.TARGET_PITCH_ANGLE  # 72°


def _wrap_sector(d: float) -> tuple[float, int]:
    """把角度差折算到 (−36°, 36°]，返回 (折算后的差, 跨过的靶数 k)。"""
    k = int(round(d / SECTOR))
    return d - k * SECTOR, k


@dataclass
class MotionModel:
    kind: str = UNKNOWN
    omega: float = 0.0            # 匀速角速度（带符号）
    sign: float = 1.0             # 正弦模型转向
    a: float = 0.0
    w: float = 0.0
    p: float = 0.0
    c0: float = 0.0
    t_ref: float = 0.0            # 拟合时的时间零点
    rms: float = 0.0
    rms_linear: float = 0.0
    span: float = 0.0             # 拟合数据时长

    def psi(self, t: np.ndarray | float):
        """模型下的转角（相对量，只用于做差）。"""
        tt = np.asarray(t, dtype=float) - self.t_ref
        if self.kind == SINE:
            return self.c0 + self.sign * (config.BIG_SPEED_SUM * tt - self.a * (tt + np.cos(self.w * tt + self.p) / self.w))
        return self.c0 + self.omega * tt

    def speed(self, t: float) -> float:
        tt = t - self.t_ref
        if self.kind == SINE:
            return self.sign * (self.a * math.sin(self.w * tt + self.p) + config.BIG_SPEED_SUM - self.a)
        return self.omega


@dataclass
class TrackerParams:
    vote_radius: float = 0.03        # 轴心候选点聚类半径（m）
    vote_min_support: int = 4        # 至少被多少个"其他位置"的观测支持
    vote_min_shift: float = 0.04     # 两次观测的靶心至少相距这么远才算"其他位置"
    hub_alpha: float = 0.05          # 轴心确定后的指数平滑系数
    history: float = 4.0             # ψ 历史窗口（s）
    gap_reset: float = 1.5           # 超过这么久没看到靶就清空 ψ 历史
    static_omega: float = 0.08       # |ω| 小于它视为静止
    sine_min_span: float = 1.2       # 正弦拟合所需最短数据时长（s）
    sine_gain: float = 0.6           # 正弦残差 < 匀速残差 × 该值 才采用正弦模型
    local_span: float = 0.35         # 数据不足时的局部线性拟合窗口（s）
    cp_window: float = 0.4           # 变点检测：局部斜率窗口（s）
    cp_thresh: float = 0.3           # 变点检测：局部斜率与模型转速的偏差阈值（rad/s）
    cp_frames: int = 4               # 变点检测：连续超阈值帧数
    hub_reject_frames: int = 8       # 轴心自检：连续多少帧半径不符就作废


class RuneTracker:
    """单个能量机关的跟踪器。"""

    def __init__(self, params: Optional[TrackerParams] = None):
        self.p = params or TrackerParams()
        self.hub: Optional[np.ndarray] = None
        self.hub_support = 0
        self.normal: Optional[np.ndarray] = None
        self.u = np.array([1.0, 0.0, 0.0])
        self.v = np.array([0.0, 0.0, 1.0])
        self._votes: deque = deque(maxlen=400)   # (t, center, cands(4,3))
        self.t_hist: deque = deque()
        self.psi_hist: deque = deque()
        self.psi = 0.0
        self.last_phi: Optional[float] = None
        self.last_t: Optional[float] = None
        self.last_center: Optional[np.ndarray] = None
        self.radius = config.RUNE_RADIUS
        self.target_id = 0
        self.target_since: Optional[float] = None
        self.model = MotionModel()
        self._last_sine_fit = -1e9
        self._recent: deque = deque()    # (t, center)：不依赖轴心的静止判定
        self._cp_count = 0
        self.change_points = 0
        self._bad_radius = 0
        self.hub_rejects = 0
        self.still = False

    # ------------------------------------------------------------ 输入
    def update(self, t: float, center: np.ndarray, normal: np.ndarray, axes: np.ndarray) -> None:
        """喂入一帧待激活靶观测。

        center: 靶心（G 系）；normal: 板面法线（G 系，指向机关背面）；
        axes: (2,3) PnP 给出的板面内两轴（G 系），顺序/正负无所谓。
        """
        if self.last_t is not None and t - self.last_t > self.p.gap_reset:
            self._reset_motion()
        self._update_plane(normal)
        self._vote(t, center, axes)

        new_target = False
        if self.hub is not None:
            rel = center - self.hub
            phi = math.atan2(float(rel @ self.v), float(rel @ self.u))
            r = math.hypot(float(rel @ self.u), float(rel @ self.v))
            if abs(r - config.RUNE_RADIUS) < 0.05:
                self.radius = 0.95 * self.radius + 0.05 * r
                self._bad_radius = 0
            else:
                # 轴心自检：靶心到轴心的距离应恒为 0.35 m，连续不符说明轴心投错了 → 作废重投
                self._bad_radius += 1
                if self._bad_radius >= self.p.hub_reject_frames:
                    self.hub = None
                    self._votes.clear()
                    self._reset_motion()
                    self._bad_radius = 0
                    self.hub_rejects += 1
                    self.last_center = center.copy()
                    self.last_t = t
                    return
            if self.last_phi is None:
                new_target = True
            else:
                # 用模型预测的转角增量做展开基准：短暂丢靶（找靶、换靶）后也能接上，不必清空历史
                pred = self.predict_delta(self.last_t, t) if self.model.kind in (CONSTANT, SINE) else 0.0
                raw = math.atan2(math.sin(phi - self.last_phi), math.cos(phi - self.last_phi))
                d, k = _wrap_sector(raw - pred)
                d += pred
                if k != 0:
                    new_target = True
                self.psi += d
            self.last_phi = phi
            self.t_hist.append(t)
            self.psi_hist.append(self.psi)
            while self.t_hist and t - self.t_hist[0] > self.p.history:
                self.t_hist.popleft()
                self.psi_hist.popleft()
            self._fit()
        else:
            if self.last_center is None or np.linalg.norm(center - self.last_center) > 0.1:
                new_target = True
        if new_target:
            self.target_id += 1
            self.target_since = t
            self._recent.clear()
        self._recent.append((t, center.copy()))
        while self._recent and t - self._recent[0][0] > 0.4:
            self._recent.popleft()
        pts = np.array([c for _, c in self._recent])
        self.still = (t - self._recent[0][0] >= 0.15 and
                      float(np.max(np.linalg.norm(pts - pts.mean(axis=0), axis=1))) < 0.012)
        self.last_center = center.copy()
        self.last_t = t

    def _reset_motion(self):
        self.t_hist.clear()
        self.psi_hist.clear()
        self.last_phi = None
        self.model = MotionModel()

    def _update_plane(self, normal: np.ndarray):
        n = normal / np.linalg.norm(normal)
        if self.normal is None:
            self.normal = n
        else:
            self.normal = self.normal * 0.97 + n * 0.03
            self.normal /= np.linalg.norm(self.normal)
        # 板面内基：u 取水平方向（与 G 的 z 轴、法线都垂直），v = n × u 朝上
        u = np.cross(np.array([0.0, 0.0, 1.0]), self.normal)
        if np.linalg.norm(u) < 1e-6:
            return
        u /= np.linalg.norm(u)
        v = np.cross(self.normal, u)
        if v[2] < 0:
            u, v = -u, -v
        # 保证 u 指向 G 的 +x（画面右侧）
        if u[0] < 0:
            u = -u
            v = np.cross(self.normal, u)
            if v[2] < 0:
                v = -v
        self.u, self.v = u, v

    # ------------------------------------------------------------ 轴心投票
    def _vote(self, t: float, center: np.ndarray, axes: np.ndarray):
        R = config.RUNE_RADIUS
        a0 = axes[0] / np.linalg.norm(axes[0])
        a1 = axes[1] / np.linalg.norm(axes[1])
        cands = np.stack([center + R * a0, center - R * a0, center + R * a1, center - R * a1])
        if not self._votes or t - self._votes[-1][0] > 0.03:
            self._votes.append((t, center.copy(), cands))
        while self._votes and t - self._votes[0][0] > 6.0:
            self._votes.popleft()

        if self.hub is not None:
            # 已确定：取与轴心最近的候选点做平滑精修
            d = np.linalg.norm(cands - self.hub, axis=1)
            j = int(np.argmin(d))
            if d[j] < 2 * self.p.vote_radius:
                self.hub = (1 - self.p.hub_alpha) * self.hub + self.p.hub_alpha * cands[j]
            return

        supports = np.zeros(4, dtype=int)
        sums = [cands[j].copy() for j in range(4)]
        for (_, c_old, cand_old) in self._votes:
            if np.linalg.norm(c_old - center) < self.p.vote_min_shift:
                continue
            for j in range(4):
                d = np.linalg.norm(cand_old - cands[j], axis=1)
                k = int(np.argmin(d))
                if d[k] < self.p.vote_radius:
                    supports[j] += 1
                    sums[j] += cand_old[k]
        order = np.argsort(-supports)
        best, second = supports[order[0]], supports[order[1]]
        if best >= self.p.vote_min_support and second * 3 <= best:
            self.hub = sums[order[0]] / (best + 1)
            self.hub_support = int(best)

    # ------------------------------------------------------------ 拟合
    def _check_change_point(self):
        """变点检测：阶段切换（小↔大、静止↔转动）后，历史窗口里混着旧阶段的数据会把拟合带偏。

        用最近 cp_window 秒的局部线性斜率（≈窗口中点的瞬时转速，噪声约 0.01 rad/s）与当前模型
        在同一时刻的转速比较，连续 cp_frames 帧偏差 > cp_thresh 就丢弃更早的历史。
        """
        m = self.model
        if m.kind not in (CONSTANT, SINE, STATIC) or m.span < 0.6:
            self._cp_count = 0
            return
        t = np.fromiter(self.t_hist, float)
        y = np.fromiter(self.psi_hist, float)
        sel = t >= t[-1] - self.p.cp_window
        if sel.sum() < 8:
            return
        tm = t[sel].mean()
        slope = float(np.polyfit(t[sel] - tm, y[sel], 1)[0])
        model_speed = 0.0 if m.kind == STATIC else m.speed(tm)
        if abs(slope - model_speed) > self.p.cp_thresh:
            self._cp_count += 1
        else:
            self._cp_count = 0
        if self._cp_count >= self.p.cp_frames:
            keep_from = t[-1] - self.p.cp_window
            while self.t_hist and self.t_hist[0] < keep_from:
                self.t_hist.popleft()
                self.psi_hist.popleft()
            self.model = MotionModel()
            self._cp_count = 0
            self.change_points += 1

    def _fit(self):
        self._check_change_point()
        t_last = self.t_hist[-1]
        if self.model.kind == SINE and t_last - self._last_sine_fit < 0.1:
            return  # 正弦模型网格拟合较重：0.1 s 内复用（模型以绝对时间参数化，可直接外推）
        t = np.fromiter(self.t_hist, float)
        y = np.fromiter(self.psi_hist, float)
        m = MotionModel()
        if len(t) < 5:
            self.model = m
            return
        m.t_ref = t[-1]
        tt = t - m.t_ref
        m.span = float(tt[-1] - tt[0])

        # 匀速模型（整个窗口）
        A = np.stack([np.ones_like(tt), tt], axis=1)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        res = y - A @ coef
        rms_lin = float(np.sqrt(np.mean(res ** 2)))
        m.rms_linear = rms_lin

        if abs(coef[1]) < self.p.static_omega and m.span > 0.25:
            m.kind, m.omega, m.c0, m.rms = STATIC, 0.0, float(np.mean(y)), rms_lin
            self.model = m
            return

        sine = None
        if m.span >= self.p.sine_min_span:
            sine = self._fit_sine(tt, y, 1.0 if coef[1] >= 0 else -1.0)
        if sine is not None and sine[0] < rms_lin * self.p.sine_gain:
            rms, a, w, p, c0, s = sine
            m.kind, m.a, m.w, m.p, m.c0, m.sign, m.rms = SINE, a, w, p, c0, s, rms
            self.model = m
            self._last_sine_fit = float(t[-1])
            return

        if m.span >= 0.8 and rms_lin < 0.03:
            m.kind, m.omega, m.c0, m.rms = CONSTANT, float(coef[1]), float(coef[0]), rms_lin
        else:
            # 数据不足或匀速不吻合（正弦尚未拟合出来）：用最近一小段做局部线性外推
            sel = tt >= tt[-1] - self.p.local_span
            if sel.sum() >= 3:
                A2 = A[sel]
                c2, *_ = np.linalg.lstsq(A2, y[sel], rcond=None)
                m.kind, m.omega, m.c0 = CONSTANT, float(c2[1]), float(c2[0])
                m.rms = float(np.sqrt(np.mean((y[sel] - A2 @ c2) ** 2)))
            else:
                m.kind, m.omega, m.c0, m.rms = CONSTANT, float(coef[1]), float(coef[0]), rms_lin
            m.span = min(m.span, self.p.local_span)
        self.model = m

    @staticmethod
    def _fit_sine_grid(tt, y, s, ws, ps):
        """对每个 (w, p) 关于 (c0, a) 做线性最小二乘，返回残差最小的一组。"""
        W, P = np.meshgrid(ws, ps, indexing="ij")
        W = W.reshape(-1, 1)
        P = P.reshape(-1, 1)
        f = tt[None, :] + np.cos(W * tt[None, :] + P) / W        # (G, N)
        z = y[None, :] - s * config.BIG_SPEED_SUM * tt[None, :]   # y − s·2.09·t = c0 − s·a·f
        n = tt.size
        fm = f.mean(axis=1, keepdims=True)
        zm = z.mean(axis=1, keepdims=True)
        fc, zc = f - fm, z - zm
        denom = (fc * fc).sum(axis=1)
        k = (fc * zc).sum(axis=1) / np.maximum(denom, 1e-12)      # k = −s·a
        a = -s * k
        c0 = (zm[:, 0] - k * fm[:, 0])
        res = zc - k[:, None] * fc
        rms = np.sqrt((res * res).sum(axis=1) / n)
        bad = (a < config.BIG_A_RANGE[0] - 0.1) | (a > config.BIG_A_RANGE[1] + 0.1)
        rms = np.where(bad, np.inf, rms)
        i = int(np.argmin(rms))
        return float(rms[i]), float(a[i]), float(W[i, 0]), float(P[i, 0]), float(c0[i])

    def _fit_sine(self, tt, y, s):
        ws = np.linspace(config.BIG_OMEGA_RANGE[0], config.BIG_OMEGA_RANGE[1], 7)
        ps = np.linspace(0.0, 2 * math.pi, 72, endpoint=False)
        rms, a, w, p, c0 = self._fit_sine_grid(tt, y, s, ws, ps)
        if not math.isfinite(rms):
            return None
        # 细化
        ws2 = np.clip(np.linspace(w - 0.02, w + 0.02, 9), *config.BIG_OMEGA_RANGE)
        ps2 = np.linspace(p - math.pi / 36, p + math.pi / 36, 11)
        rms, a, w, p, c0 = self._fit_sine_grid(tt, y, s, ws2, ps2)
        if not math.isfinite(rms):
            return None
        return rms, a, w, p, c0, s

    # ------------------------------------------------------------ 输出
    @property
    def ready(self) -> bool:
        """能否给出可靠预测。"""
        if self.model.kind == STATIC:
            return True
        if self.hub is not None and self.model.kind in (CONSTANT, SINE) and self.model.span >= 0.2:
            return True
        return self.still   # 轴心/模型尚未就绪时，只要靶静止就直接瞄准当前位置

    def predict_delta(self, t_now: float, t_future: float) -> float:
        if self.model.kind in (UNKNOWN, STATIC):
            return 0.0
        return float(self.model.psi(t_future) - self.model.psi(t_now))

    def predict_point(self, t_now: float, t_future: float, current_center: np.ndarray) -> np.ndarray:
        """当前待激活靶在 t_future 时刻的位置（G 系）。"""
        if self.hub is None or self.last_phi is None or self.model.kind in (UNKNOWN, STATIC):
            return current_center.copy()
        phi = self.last_phi + self.predict_delta(t_now, t_future)
        offset_n = float((current_center - self.hub) @ self.normal)
        return self.hub + self.radius * (math.cos(phi) * self.u + math.sin(phi) * self.v) + offset_n * self.normal

    def target_age(self, t: float) -> float:
        return 0.0 if self.target_since is None else t - self.target_since

    def describe(self) -> str:
        m = self.model
        if m.kind == SINE:
            return f"BIG  a={m.a:.3f} w={m.w:.3f} dir={'+' if m.sign > 0 else '-'} rms={m.rms*1e3:.1f}mrad"
        if m.kind == CONSTANT:
            return f"ROT  omega={m.omega:+.3f} rad/s rms={m.rms*1e3:.1f}mrad span={m.span:.2f}s"
        if m.kind == STATIC:
            return "STATIC"
        return "UNKNOWN"
