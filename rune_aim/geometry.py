"""任务三：待激活靶位姿解算 + 坐标变换 + 弹道补偿 → 云台所需转角。

坐标系约定（详见 config.py）::

    C  相机光学系      x 右, y 下, z 前                     ← PnP 输出在这里
    P  俯仰系          随云台转动；原点在俯仰轴心；零位时与 G 重合
    G  云台基座系      x 右(世界+X), y 前(世界+Y), z 上；原点在俯仰轴心；不随云台转动

    p_P = R_P_C · p_C + t_P_C              （相机安装外参，来自 launcher/model.sdf）
    p_G = Rz(yaw) · Rx(pitch) · p_P        （云台当前姿态，来自 /gimbal_to_vision）

瞄准：给定 G 系中的目标点 T，求 (yaw, pitch) 使从出球点射出的球（速度 v，受重力）经过 T。
* 枪管轴线在 P 系里位于 x=0 平面内 → yaw 有闭式解 yaw = atan2(−Tx, Ty)；
* 枪管比俯仰轴低 0.145 m、出球点在轴心前 0.12 m，且随 pitch 转动 → pitch 用牛顿迭代求解
  "落点高度误差 = 0"。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from . import config


# ---------------------------------------------------------------- 旋转
def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def gimbal_rotation(yaw: float, pitch: float) -> np.ndarray:
    """R_G_P：俯仰系 → 基座系。"""
    return rot_z(yaw) @ rot_x(pitch)


def cam_point_to_gimbal(p_cam: np.ndarray, yaw: float, pitch: float) -> np.ndarray:
    return gimbal_rotation(yaw, pitch) @ (config.R_P_CAM @ p_cam + config.CAM_IN_P)


def cam_vector_to_gimbal(v_cam: np.ndarray, yaw: float, pitch: float) -> np.ndarray:
    return gimbal_rotation(yaw, pitch) @ (config.R_P_CAM @ v_cam)


def gimbal_point_to_cam(p_g: np.ndarray, yaw: float, pitch: float) -> np.ndarray:
    p_p = gimbal_rotation(yaw, pitch).T @ p_g
    return config.R_P_CAM.T @ (p_p - config.CAM_IN_P)


def project(p_cam: np.ndarray, K: np.ndarray) -> Optional[Tuple[float, float]]:
    if p_cam[2] <= 1e-6:
        return None
    u = K[0, 0] * p_cam[0] / p_cam[2] + K[0, 2]
    v = K[1, 1] * p_cam[1] / p_cam[2] + K[1, 2]
    return float(u), float(v)


# ---------------------------------------------------------------- PnP
@dataclass
class PlatePose:
    rvec: np.ndarray
    tvec: np.ndarray          # 靶心在相机系中的位置（m）
    R: np.ndarray             # 物体系 → 相机系
    reproj_err: float         # 平均重投影误差（px）

    @property
    def normal_cam(self) -> np.ndarray:
        """靶面法线（物体系 +z，指向靶板背面，即远离相机）。"""
        return self.R[:, 2]

    @property
    def distance(self) -> float:
        return float(np.linalg.norm(self.tvec))


def solve_plate_pose(image_points: np.ndarray, object_points: np.ndarray,
                     K: np.ndarray, dist: np.ndarray) -> Optional[PlatePose]:
    """平面 PnP：用 IPPE（对共面点给出两个候选解并取重投影误差小的一个）。"""
    if image_points is None or len(image_points) < 4:
        return None
    ok, rvec, tvec = cv2.solvePnP(object_points, image_points, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    # 用 LM 再精修一次
    rvec, tvec = cv2.solvePnPRefineLM(object_points, image_points, K, dist, rvec, tvec)
    proj, _ = cv2.projectPoints(object_points, rvec, tvec, K, dist)
    err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - image_points, axis=1)))
    R, _ = cv2.Rodrigues(rvec)
    tvec = tvec.reshape(3)
    if tvec[2] <= 0:
        return None
    return PlatePose(rvec.reshape(3), tvec, R, err)


# ---------------------------------------------------------------- 弹道 / 瞄准
@dataclass
class AimSolution:
    yaw: float
    pitch: float
    flight_time: float
    converged: bool


def _muzzle_2d(pitch: float) -> Tuple[float, float]:
    """出球点在 (水平前向, 竖直) 平面内的位置（G 系，随 pitch 变化）。"""
    m = config.MUZZLE_IN_P
    f = m[1] * math.cos(pitch) - m[2] * math.sin(pitch)
    u = m[1] * math.sin(pitch) + m[2] * math.cos(pitch)
    return f, u


def _height_at(pitch: float, d: float, v: float, g: float) -> Tuple[float, float]:
    """以仰角 pitch 发射，球飞到水平距离 d 时的高度与飞行时间（无空气阻力）。"""
    f, u = _muzzle_2d(pitch)
    vx = v * math.cos(pitch)
    t = (d - f) / max(vx, 1e-6)
    return u + v * math.sin(pitch) * t - 0.5 * g * t * t, t


def solve_aim(target_g: np.ndarray, bullet_speed: float = config.DEFAULT_BULLET_SPEED,
              gravity: float = config.GRAVITY, use_gravity: bool = True) -> AimSolution:
    """求击中 G 系目标点所需的云台绝对角 (yaw, pitch) 以及飞行时间。"""
    x, y, z = map(float, target_g)
    yaw = math.atan2(-x, y)
    d = math.hypot(x, y)
    g = gravity if use_gravity else 0.0
    pitch = math.atan2(z, d)  # 初值：直线瞄准
    converged = False
    t = 0.0
    for _ in range(20):  # 牛顿迭代 h(pitch) = z
        h, t = _height_at(pitch, d, bullet_speed, g)
        err = z - h
        if abs(err) < 1e-5:
            converged = True
            break
        eps = 1e-4
        h2, _ = _height_at(pitch + eps, d, bullet_speed, g)
        dh = (h2 - h) / eps
        if abs(dh) < 1e-9:
            break
        pitch += max(-0.2, min(0.2, err / dh))
    return AimSolution(yaw, pitch, t, converged)


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))
