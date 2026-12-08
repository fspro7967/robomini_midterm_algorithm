"""predictor 离线测试：合成小/大能量机关运动（含测量噪声与换靶），检查轴心、模型与预测误差。

    python3 -m pytest tests/ -q      或      python3 tests/test_predictor.py
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rune_aim import config  # noqa: E402
from rune_aim.predictor import CONSTANT, SINE, STATIC, RuneTracker  # noqa: E402

HUB = np.array([0.0, 1.947, 0.288])
U = np.array([1.0, 0.0, 0.0])
V = np.array([0.0, 0.0, 1.0])
N = np.array([0.0, 1.0, 0.0])


def simulate(speed_fn, duration=4.0, dt=1 / 50, noise=0.003, switch_every=1.0, seed=0, sign=1.0):
    rng = np.random.default_rng(seed)
    tr = RuneTracker()
    ang = 0.3
    k = 0
    t = 0.0
    errs = []
    while t < duration:
        if t > 0 and int(t / switch_every) != int((t - dt) / switch_every):
            k = (k + rng.integers(1, 5)) % 5  # 换靶
        phi = ang + k * config.TARGET_PITCH_ANGLE
        c = HUB + config.RUNE_RADIUS * (math.cos(phi) * U + math.sin(phi) * V) + rng.normal(0, noise, 3)
        # PnP 的板面内两轴：随靶转动，且有 90° 的不确定性
        rot = phi + rng.integers(0, 4) * math.pi / 2
        axes = np.stack([math.cos(rot) * U + math.sin(rot) * V, -math.sin(rot) * U + math.cos(rot) * V])
        tr.update(t, c, N, axes)
        # 0.25 s 预测误差
        if tr.ready and t > 2.0:
            h = 0.25
            # 真值：积分 speed
            ts = np.linspace(t, t + h, 50)
            dphi = sign * np.trapezoid([speed_fn(x) for x in ts], ts)
            truth = HUB + config.RUNE_RADIUS * (math.cos(phi + dphi) * U + math.sin(phi + dphi) * V)
            pred = tr.predict_point(t, t + h, c)
            errs.append(np.linalg.norm(pred - truth))
        ang += sign * speed_fn(t) * dt
        t += dt
    return tr, np.array(errs)


def test_static():
    tr, _ = simulate(lambda t: 0.0, duration=3.0)
    assert tr.hub is not None and np.linalg.norm(tr.hub - HUB) < 0.01
    assert tr.model.kind == STATIC


def test_small():
    tr, errs = simulate(lambda t: config.SMALL_SPEED, sign=-1.0)
    assert np.linalg.norm(tr.hub - HUB) < 0.01
    assert tr.model.kind == CONSTANT and abs(tr.model.omega + config.SMALL_SPEED) < 0.03
    assert np.percentile(errs, 95) < 0.02, np.percentile(errs, 95)


def test_big():
    a, w = 0.9, 1.95
    tr, errs = simulate(lambda t: a * math.sin(w * t) + config.BIG_SPEED_SUM - a, duration=6.0)
    assert np.linalg.norm(tr.hub - HUB) < 0.01
    assert tr.model.kind == SINE, tr.describe()
    assert abs(tr.model.a - a) < 0.08 and abs(tr.model.w - w) < 0.05, tr.describe()
    assert np.percentile(errs, 95) < 0.03, np.percentile(errs, 95)


def test_stage_change():
    """小 → 大 → 小 切换：变点检测应及时丢弃旧阶段数据。"""
    a, w = 1.0, 1.9

    def spd(t):
        if t < 4.0 or t >= 9.0:
            return config.SMALL_SPEED
        return a * math.sin(w * (t - 4.0)) + config.BIG_SPEED_SUM - a

    tr = RuneTracker()
    rng = np.random.default_rng(1)
    ang, t, dt = 0.0, 0.0, 1 / 50
    kinds = {}
    while t < 13.0:
        c = HUB + config.RUNE_RADIUS * (math.cos(ang) * U + math.sin(ang) * V) + rng.normal(0, 0.003, 3)
        axes = np.stack([math.cos(ang) * U + math.sin(ang) * V, -math.sin(ang) * U + math.cos(ang) * V])
        tr.update(t, c, N, axes)
        kinds[round(t, 2)] = (tr.model.kind, tr.model.speed(t) if tr.model.kind != "unknown" else None)
        ang += spd(t) * dt
        t += dt
    assert tr.change_points >= 2
    # 大符阶段后段应为正弦模型，回到小符后段应为匀速且转速正确
    assert kinds[8.5][0] == SINE, kinds[8.5]
    k, s = kinds[12.5]
    assert k == CONSTANT and abs(s - config.SMALL_SPEED) < 0.05, kinds[12.5]


if __name__ == "__main__":
    for f in (test_static, test_small, test_big, test_stage_change):
        f()
        print(f.__name__, "OK")
    for name, fn, s in [("small", lambda t: config.SMALL_SPEED, -1.0),
                        ("big", lambda t: 0.9 * math.sin(1.95 * t) + 1.19, 1.0)]:
        tr, e = simulate(fn, duration=6.0, sign=s)
        print(f"{name}: {tr.describe()}  0.25s 预测误差 中位 {np.median(e)*1000:.1f} mm, P95 {np.percentile(e, 95)*1000:.1f} mm")
