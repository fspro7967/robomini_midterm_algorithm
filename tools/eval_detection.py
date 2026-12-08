#!/usr/bin/env python3
"""任务一评估：把检测结果与裁判真值逐靶对比（仅评估，不参与算法）。

做法：用 /rune/state 的 target_angles 算出 5 个靶心的真实 G 系坐标，按图像时刻的云台角投影到
画面中；落在画面内的靶与检测结果按像素距离匹配，统计 真值状态 × 检测状态 的混淆矩阵。
同时把真值转速 speed 记到 CSV，用于和 Task4 的速度拟合结果对比。

    python3 tools/eval_detection.py --duration 60 --csv output/truth.csv
（运行期间另开终端跑 Task4_autoaim.py，让机关经历各个阶段）
"""

import argparse
import math
import os
import sys
import time
from collections import Counter, deque

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robomini_interfaces.msg import GimbalToVision, RuneState  # noqa: E402
from rune_aim import config  # noqa: E402
from rune_aim.detector import RuneDetector  # noqa: E402
from rune_aim.geometry import gimbal_point_to_cam, project  # noqa: E402
from rune_aim.ros_utils import image_to_bgr, init_ros, stamp_to_sec  # noqa: E402

NAMES = {0: "off", 1: "pending", 2: "active"}


class Eval(Node):
    def __init__(self, csv_path):
        super().__init__("eval_detection")
        self.det = RuneDetector()
        self.states = deque(maxlen=100)
        self.g = None
        self.msg = None
        self.conf = Counter()
        self.frames = 0
        self.skipped = 0
        self.csv = open(csv_path, "w") if csv_path else None
        if self.csv:
            self.csv.write("t,mode,speed,hub_angle\n")
        self.create_subscription(Image, "/camera/image_raw", lambda m: setattr(self, "msg", m), qos_profile_sensor_data)
        self.create_subscription(GimbalToVision, "/gimbal_to_vision", lambda m: setattr(self, "g", m), 10)
        self.create_subscription(RuneState, "/rune/state", self.on_state, 10)

    def on_state(self, m):
        t = stamp_to_sec(m.stamp)
        self.states.append((t, m))
        if self.csv:
            self.csv.write(f"{t:.4f},{m.mode},{m.speed:.5f},{m.hub_angle:.5f}\n")

    def step(self):
        msg, self.msg = self.msg, None
        if msg is None or self.g is None or not self.states:
            return
        t = stamp_to_sec(msg.header.stamp)
        ts, st = min(self.states, key=lambda x: abs(x[0] - t))
        near = [m for (tt, m) in self.states if abs(tt - t) < 0.12]
        if any(list(m.target_states) != list(st.target_states) for m in near):
            self.skipped += 1
            return  # 灯态切换前后 0.12 s 内的帧不评估（真值 20 Hz，与图像时刻对不齐）
        if abs(ts - t) > 0.03 or abs(self.g.yaw_vel) > 0.05 or abs(self.g.pitch_vel) > 0.05:
            return  # 只评估真值时刻对得上、云台基本静止的帧（避免投影误差干扰统计）
        if abs(st.speed) > 0.05:
            # 机关在转：真值角按转速外推到图像时刻
            dt = t - ts
        else:
            dt = 0.0
        targets = self.det.detect(image_to_bgr(msg))
        used = set()
        self.frames += 1
        for i in range(5):
            th = st.target_angles[i] - st.speed * dt
            pg = np.array([config.RUNE_RADIUS * math.cos(th), 1.947, 0.288 + config.RUNE_RADIUS * math.sin(th)])
            px = project(gimbal_point_to_cam(pg, self.g.yaw, self.g.pitch), config.DEFAULT_K)
            if px is None or not (30 < px[0] < 1250 and 30 < px[1] < 690):
                continue
            best, bd = None, 40.0
            for k, tg in enumerate(targets):
                d = float(np.hypot(tg.center[0] - px[0], tg.center[1] - px[1]))
                if k not in used and d < bd:
                    best, bd = k, d
            det = "none"
            if best is not None:
                used.add(best)
                det = targets[best].state
            self.conf[(NAMES[int(st.target_states[i])], det)] += 1
        for k, tg in enumerate(targets):
            if k not in used:
                self.conf[("(no target)", tg.state)] += 1

    def report(self):
        print(f"\n评估帧数: {self.frames}（灯态切换附近跳过 {self.skipped} 帧）")
        rows = ["pending", "active", "off", "(no target)"]
        cols = ["pending", "active", "none"]
        print(f"{'真值 \\ 检测':<14}" + "".join(f"{c:>10}" for c in cols))
        for r in rows:
            print(f"{r:<14}" + "".join(f"{self.conf[(r, c)]:>10}" for c in cols))
        tp = self.conf[("pending", "pending")] + self.conf[("active", "active")] + self.conf[("off", "none")]
        total = sum(v for (r, c), v in self.conf.items() if r != "(no target)")
        if total:
            print(f"逐靶状态识别准确率: {tp}/{total} = {100.0 * tp / total:.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=60.0, help="评估时长（墙钟秒）")
    ap.add_argument("--csv", help="真值转速 CSV")
    args = ap.parse_args()
    init_ros()
    n = Eval(args.csv)
    t0 = time.time()
    try:
        while time.time() - t0 < args.duration:
            rclpy.spin_once(n, timeout_sec=0.02)
            n.step()
    except KeyboardInterrupt:
        pass
    n.report()
    if n.csv:
        n.csv.close()
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
