#!/usr/bin/env python3
"""任务三：解算待激活靶的位姿，并计算枪管由当前朝向瞄准目标所需的转角。

    python3 Task3_pose.py                 # 只解算并显示，不动云台
    python3 Task3_pose.py --aim           # 解算后把云台转到目标角（mode=1），验证转角是否正确
    python3 Task3_pose.py --aim --fire    # 转到位后打一发，验证弹道补偿（命中结果看 /rune/hit）

画面上显示：靶板坐标轴（PnP 结果）、靶心距离、靶心在相机系 / 云台系的坐标、
不含重力的几何转角与含重力补偿的枪管转角 Δyaw / Δpitch。
--truth 打开时额外订阅 /rune/state（裁判真值），只用于在画面上显示 PnP 误差，不参与解算。
"""

import argparse
import math
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from robomini_interfaces.msg import GimbalToVision, RuneState, VisionToGimbal
from rune_aim import config
from rune_aim.detector import PENDING, DetectorParams, RuneDetector, draw_targets
from rune_aim.geometry import (cam_point_to_gimbal, cam_vector_to_gimbal, solve_aim,
                               solve_plate_pose)
from rune_aim.ros_utils import image_to_bgr, init_ros

# 机关几何真值（仅 --truth 评估用）：蓝方灯条表面中心 = 轴心 + 0.35·(cosθ, 0, sinθ)
RUNE_AXIS_WORLD = {"blue": np.array([0.0, -0.123, 0.928]), "red": np.array([0.0, 0.123, 0.928])}
PIVOT_WORLD = {"blue": np.array([0.0, -2.07, 0.64]), "red": np.array([0.0, 2.07, 0.64])}
#: 观察位俯仰角：机关轴心比俯仰轴高 0.29 m、远 1.95 m → atan(0.29/1.95) ≈ 8.5°，取 0.15 rad 让整个机关入画
HOME_PITCH = 0.15


def put(img, text, y, color=(255, 255, 255)):
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


class Task3Node(Node):
    def __init__(self, args):
        super().__init__("task3_pose")
        self.args = args
        self.det = RuneDetector(DetectorParams(color=args.color))
        self.K, self.D = config.DEFAULT_K.copy(), config.DEFAULT_DIST.copy()
        self.frame = None
        self.gimbal = None
        self.truth = None
        self.create_subscription(Image, "/camera/image_raw", self.on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/camera/camera_info", self.on_info, 1)
        self.create_subscription(GimbalToVision, "/gimbal_to_vision", self.on_gimbal, 10)
        if args.truth:
            self.create_subscription(RuneState, "/rune/state", lambda m: setattr(self, "truth", m), 1)
        self.pub = self.create_publisher(VisionToGimbal, "/vision_to_gimbal", 10)
        self.goal = None
        self.fired_for_goal = False

    def on_image(self, msg):
        self.frame = image_to_bgr(msg)

    def on_info(self, msg):
        self.K = np.array(msg.k, dtype=float).reshape(3, 3)
        if len(msg.d) >= 4:
            self.D = np.array(msg.d, dtype=float)

    def on_gimbal(self, msg):
        self.gimbal = msg

    def send(self, mode, yaw, pitch):
        m = VisionToGimbal()
        m.mode, m.yaw, m.pitch = int(mode), float(yaw), float(pitch)
        self.pub.publish(m)

    def process(self, frame):
        g = self.gimbal
        yaw_now, pitch_now = (g.yaw, g.pitch) if g else (0.0, 0.0)
        speed = g.bullet_speed if g and g.bullet_speed > 0 else config.DEFAULT_BULLET_SPEED
        targets = self.det.detect(frame)
        vis = draw_targets(frame.copy(), targets)
        put(vis, f"gimbal yaw {math.degrees(yaw_now):+.2f} deg  pitch {math.degrees(pitch_now):+.2f} deg", 58)
        pend = [t for t in targets if t.state == PENDING]
        if not pend:
            put(vis, "no pending target", 88, (0, 0, 255))
            return vis, None
        t = pend[0]
        pose = solve_plate_pose(t.image_points, t.object_points, self.K, self.D)
        if pose is None:
            put(vis, "PnP failed", 88, (0, 0, 255))
            return vis, None
        cv2.drawFrameAxes(vis, self.K, self.D, pose.rvec, pose.tvec, 0.08, 3)
        p_g = cam_point_to_gimbal(pose.tvec, yaw_now, pitch_now)
        n_g = cam_vector_to_gimbal(pose.normal_cam, yaw_now, pitch_now)
        geo = solve_aim(p_g, speed, use_gravity=False)
        aim = solve_aim(p_g, speed)
        dyaw, dpitch = aim.yaw - yaw_now, aim.pitch - pitch_now
        y = 88
        put(vis, f"PnP: dist {pose.distance:.3f} m  reproj {pose.reproj_err:.2f} px", y); y += 28
        put(vis, f"cam  xyz ({pose.tvec[0]:+.3f}, {pose.tvec[1]:+.3f}, {pose.tvec[2]:+.3f}) m", y); y += 28
        put(vis, f"G    xyz ({p_g[0]:+.3f}, {p_g[1]:+.3f}, {p_g[2]:+.3f}) m  normal ({n_g[0]:+.2f},{n_g[1]:+.2f},{n_g[2]:+.2f})", y); y += 28
        put(vis, f"geometric turn : dyaw {math.degrees(geo.yaw - yaw_now):+.2f}  dpitch {math.degrees(geo.pitch - pitch_now):+.2f} deg", y); y += 28
        put(vis, f"barrel turn(+g): dyaw {math.degrees(dyaw):+.2f}  dpitch {math.degrees(dpitch):+.2f} deg"
                 f"  (flight {aim.flight_time*1000:.0f} ms)", y, (0, 255, 255)); y += 28
        if self.truth is not None:
            st = self.truth
            idx = [i for i, s in enumerate(st.target_states) if s == 1]
            if idx:
                th = st.target_angles[idx[0]]
                side = self.args.color
                truth_w = RUNE_AXIS_WORLD[side] + config.RUNE_RADIUS * np.array([math.cos(th), 0.0, math.sin(th)])
                truth_g = truth_w - PIVOT_WORLD[side]
                if side == "red":
                    truth_g = np.array([-truth_g[0], -truth_g[1], truth_g[2]])
                e = (p_g - truth_g) * 1000
                put(vis, f"[truth check] PnP error ({e[0]:+.1f}, {e[1]:+.1f}, {e[2]:+.1f}) mm", y, (180, 180, 255))
        return vis, (aim, dyaw, dpitch)

    def control(self, result):
        if not self.args.aim or self.gimbal is None:
            return
        if result is None:
            if self.goal is None:  # 还没看到过靶：抬头看向机关中心（观察位）
                self.send(1, 0.0, HOME_PITCH)
            return
        aim, dyaw, dpitch = result
        # 换靶（目标角跳变 > 3°）时打印一次所需转角并允许再开一枪
        if self.goal is None or math.hypot(aim.yaw - self.goal[0], aim.pitch - self.goal[1]) > math.radians(3.0):
            self.fired_for_goal = False
            self.get_logger().info(
                f"新目标：需转 dyaw={math.degrees(dyaw):+.2f}° dpitch={math.degrees(dpitch):+.2f}° "
                f"→ 绝对角 yaw={math.degrees(aim.yaw):+.2f}° pitch={math.degrees(aim.pitch):+.2f}°")
        # 每帧用最新解算结果闭环更新目标角（云台运动中的图像/角度不同步误差会随静止自动消除）
        self.goal = (aim.yaw, aim.pitch)
        g = self.gimbal
        settled = (abs(dyaw) < math.radians(0.3) and abs(dpitch) < math.radians(0.3)
                   and abs(g.yaw_vel) < 0.02 and abs(g.pitch_vel) < 0.02)
        fire = self.args.fire and settled and not self.fired_for_goal
        self.send(2 if fire else 1, self.goal[0], self.goal[1])
        if fire:
            self.fired_for_goal = True
            self.get_logger().info("云台到位，发射一发")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--color", default="blue", choices=["blue", "red"])
    ap.add_argument("--aim", action="store_true", help="把云台转到解算出的目标角")
    ap.add_argument("--fire", action="store_true", help="到位后打一发（需 --aim）")
    ap.add_argument("--truth", action="store_true", help="显示与裁判真值的 PnP 误差（仅评估）")
    ap.add_argument("--save", help="保存视频路径，例如 output/task3.mp4")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    init_ros()
    node = Task3Node(args)
    writer = None
    last_log = 0.0
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            if node.frame is None:
                continue
            frame, node.frame = node.frame, None
            vis, result = node.process(frame)
            node.control(result)
            if result and time.time() - last_log > 1.0:
                aim, dyaw, dpitch = result
                node.get_logger().info(f"Δyaw={math.degrees(dyaw):+.2f}° Δpitch={math.degrees(dpitch):+.2f}° "
                                       f"(abs yaw={math.degrees(aim.yaw):+.2f}° pitch={math.degrees(aim.pitch):+.2f}°)")
                last_log = time.time()
            if args.save:
                if writer is None:
                    h, w = vis.shape[:2]
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
                writer.write(vis)
            if not args.no_show:
                cv2.imshow("Task3 pose & turn angle", vis)
                if cv2.waitKey(1) in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if writer:
            writer.release()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
