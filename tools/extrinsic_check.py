#!/usr/bin/env python3
"""外参自检：云台停在不同姿态下解算同一块静止的待激活靶，比较 G 系坐标是否一致。

若相机外参 / 俯仰轴位置 / 内参正确，不同云台姿态下解出的靶心 G 系坐标应重合（只差 PnP 噪声）。
--truth 时同时与裁判真值比较（仅评估）。用法（固定靶阶段，机关不转）::

    python3 tools/extrinsic_check.py --truth
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robomini_interfaces.msg import GimbalToVision, RuneState, VisionToGimbal  # noqa: E402
from rune_aim import config  # noqa: E402
from rune_aim.detector import PENDING, RuneDetector  # noqa: E402
from rune_aim.geometry import cam_point_to_gimbal, solve_plate_pose  # noqa: E402
from rune_aim.ros_utils import image_to_bgr, init_ros, stamp_to_sec  # noqa: E402


class Check(Node):
    def __init__(self):
        super().__init__("extrinsic_check")
        self.img = None
        self.g = None
        self.st = None
        self.create_subscription(Image, "/camera/image_raw", self.on_img, qos_profile_sensor_data)
        self.create_subscription(GimbalToVision, "/gimbal_to_vision", lambda m: setattr(self, "g", m), 10)
        self.create_subscription(RuneState, "/rune/state", lambda m: setattr(self, "st", m), 1)
        self.pub = self.create_publisher(VisionToGimbal, "/vision_to_gimbal", 10)

    def on_img(self, m):
        self.img = (stamp_to_sec(m.header.stamp), image_to_bgr(m))

    def hold(self, yaw, pitch, seconds):
        t0 = time.time()
        while time.time() - t0 < seconds:
            m = VisionToGimbal()
            m.mode, m.yaw, m.pitch = 1, yaw, pitch
            self.pub.publish(m)
            rclpy.spin_once(self, timeout_sec=0.02)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", action="store_true")
    args = ap.parse_args()
    init_ros()
    n = Check()
    det = RuneDetector()
    poses = [(y, p) for p in (0.08, 0.18, 0.28) for y in (-0.15, 0.0, 0.15)]
    rows = []
    try:
        for yaw, pitch in poses:
            n.hold(yaw, pitch, 2.5)
            n.img = None
            while n.img is None:
                n.hold(yaw, pitch, 0.05)
            _, frame = n.img
            g = n.g
            ts = [t for t in det.detect(frame) if t.state == PENDING]
            if not ts:
                print(f"yaw={yaw:+.2f} pitch={pitch:+.2f}: 视野内没有待激活靶")
                continue
            pose = solve_plate_pose(ts[0].image_points, ts[0].object_points, config.DEFAULT_K, config.DEFAULT_DIST)
            pg = cam_point_to_gimbal(pose.tvec, g.yaw, g.pitch)
            line = f"cmd yaw={yaw:+.2f} pitch={pitch:+.2f} | meas yaw={g.yaw:+.4f} pitch={g.pitch:+.4f} | G=({pg[0]:+.4f},{pg[1]:+.4f},{pg[2]:+.4f})"
            if args.truth and n.st is not None:
                idx = [i for i, s in enumerate(n.st.target_states) if s == 1]
                if idx:
                    th = n.st.target_angles[idx[0]]
                    truth = np.array([0.35 * math.cos(th), -0.123 + 2.07, 0.928 + 0.35 * math.sin(th) - 0.64])
                    e = (pg - truth) * 1000
                    line += f" | err mm=({e[0]:+.1f},{e[1]:+.1f},{e[2]:+.1f})"
            print(line)
            rows.append(pg)
        if rows:
            a = np.array(rows)
            print("G 坐标标准差 (mm):", (a.std(0) * 1000).round(1))
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
