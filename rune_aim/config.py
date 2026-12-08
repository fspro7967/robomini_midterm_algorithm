"""几何、相机与弹道常量。

所有数值来自 robomini_sim 的模型文件（energy_rune / launcher model.sdf、worlds/robomini.sdf），
并在仿真中实测核对过（见 docs/技术文档.md 第 2 节）。单位：米、弧度、秒。
"""

import math

import numpy as np

# ---------------------------------------------------------------- 能量机关
#: 靶心轨迹半径（靶心到机关转轴的距离）
RUNE_RADIUS = 0.350
#: 靶板直径（圆盘）
PLATE_DIAMETER = 0.195
#: 灯条长、宽；灯条中心到靶心的距离
BAR_LENGTH = 0.041
BAR_WIDTH = 0.020
BAR_OFFSET = 0.0475
#: 灯条两端点到靶心的距离：47.5 ∓ 20.5 mm
BAR_INNER = BAR_OFFSET - BAR_LENGTH / 2.0  # 0.027
BAR_OUTER = BAR_OFFSET + BAR_LENGTH / 2.0  # 0.068
#: 相邻两靶夹角
TARGET_PITCH_ANGLE = 2.0 * math.pi / 5.0

#: 大能量机关速度规律 spd(t) = a·sin(ω·t) + b, b = 2.090 − a（规则手册）
BIG_SPEED_SUM = 2.090
BIG_A_RANGE = (0.780, 1.045)
BIG_OMEGA_RANGE = (1.884, 2.000)
#: 小能量机关匀速 60°/s
SMALL_SPEED = math.pi / 3.0

# ---------------------------------------------------------------- 相机
IMAGE_SIZE = (1280, 720)
#: 由 horizontal_fov = 60° 推得 fx = 640 / tan(30°)；运行时优先用 /camera/camera_info
DEFAULT_K = np.array([[1108.5, 0.0, 640.0],
                      [0.0, 1108.5, 360.0],
                      [0.0, 0.0, 1.0]])
DEFAULT_DIST = np.zeros(5)

# ---------------------------------------------------------------- 云台（发射架）几何
# 坐标系 G（"云台基座系"）：原点在俯仰轴与偏航轴交点，x 向右（世界 +X）、y 向前（世界 +Y，
# 朝向机关）、z 向上。yaw 绕 +z（正值向左转），pitch 绕 +x（正值抬头）。
# 坐标系 P（"俯仰系"）：随 yaw、pitch 转动，零位时与 G 重合：p_G = Rz(yaw)·Rx(pitch)·p_P。
#
# 实测：model.sdf 中 pitch_joint 的 <pose> 相对子 link，俯仰轴位于 pitch_link 原点上方 0.145 m
# （pitch=0.398 时 gz 读出 pitch_link 原点 (0, 0.0562, 0.1963)，与此吻合）。
PITCH_AXIS_ABOVE_LINK = 0.145
#: 相机光心在 P 系中的位置（pitch_link 内 (0, 0.036, 0.075) 再减去 0.145）
CAM_IN_P = np.array([0.0, 0.036, 0.075 - PITCH_AXIS_ABOVE_LINK])
#: 相机光学系（x 右, y 下, z 前）→ P 系 的旋转：列向量依次是相机 x/y/z 轴在 P 系中的方向
R_P_CAM = np.array([[1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, -1.0, 0.0]])
#: 出球点在 P 系中的位置：muzzle_link (0, 0.095, 0) + 沿枪管 muzzle_offset 0.025，再减 0.145
MUZZLE_IN_P = np.array([0.0, 0.095 + 0.025, -PITCH_AXIS_ABOVE_LINK])
#: 枪管方向（P 系 +y）
BARREL_DIR_P = np.array([0.0, 1.0, 0.0])

YAW_LIMIT = math.radians(90.0)
PITCH_MIN = math.radians(-10.0)
PITCH_MAX = math.radians(45.0)

# ---------------------------------------------------------------- 弹道
GRAVITY = 9.8
DEFAULT_BULLET_SPEED = 12.0
