#!/usr/bin/env python3
"""任务四：部署到 robomini_sim，自动击打四个阶段的能量机关。

数据流（只用相机图像 + 云台反馈，不读取裁判真值）::

    /camera/image_raw ─▶ 灯效识别(任务一) ─▶ 待激活靶 PnP(任务三) ─▶ G 系靶心/法线
                                                                     │
    /gimbal_to_vision ─▶ 云台角(图像时刻) ──────────────────────────┘
                                                                     ▼
                     轴心投票 + 相位展开 + 速度模型拟合(predictor) ─▶ 预测 t_fire + 飞行时间 时刻的靶位置
                                                                     ▼
                         弹道解算 yaw/pitch + 速度前馈 ─▶ 开火判据 ─▶ /vision_to_gimbal

用法（先启动仿真：ros2 launch robomini_sim sim.launch.py）::

    python3 Task4_autoaim.py                          # 带调试窗口
    python3 Task4_autoaim.py --record output/task4.mp4 --log output/task4.csv
    python3 Task4_autoaim.py --no-show                # 无窗口（远程/无显示器）

--referee 会在画面角落叠加 /score 的计分（仅展示，不参与决策）。
"""

import argparse
import csv
import math
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from robomini_interfaces.msg import GimbalToVision, ScoreBoard, VisionToGimbal
from rune_aim import config
from rune_aim.detector import PENDING, DetectorParams, RuneDetector, draw_targets
from rune_aim.geometry import (cam_point_to_gimbal, cam_vector_to_gimbal, gimbal_point_to_cam,
                               project, solve_aim, solve_plate_pose)
from rune_aim.predictor import SINE, STATIC, RuneTracker
from rune_aim.ros_utils import image_to_bgr, init_ros, stamp_to_sec

HOME_YAW, HOME_PITCH = 0.0, 0.15   # 观察位：整个机关都在视野内
SWITCH_INTERVAL = 3.0              # 规则：待激活靶 3 s 未命中即换靶
MIN_FIRE_INTERVAL = 0.34           # 发射架射频上限 3 发/s


def put(img, text, org, color=(255, 255, 255), scale=0.6):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


class AutoAim(Node):
    def __init__(self, args):
        super().__init__("rune_autoaim", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.args = args
        self.det = RuneDetector(DetectorParams(color=args.color))
        self.tracker = RuneTracker()
        self.K, self.D = config.DEFAULT_K.copy(), config.DEFAULT_DIST.copy()
        self.msg = None
        self.gimbal_hist = deque(maxlen=200)    # (t_sim, msg)
        self.score = None
        self.create_subscription(Image, args.topic, self.on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/camera/camera_info", self.on_info, 1)
        self.create_subscription(GimbalToVision, "/gimbal_to_vision", self.on_gimbal, 20)
        if args.referee:
            self.create_subscription(ScoreBoard, "/score", lambda m: setattr(self, "score", m), 1)
        self.pub = self.create_publisher(VisionToGimbal, "/vision_to_gimbal", 10)

        self.last_seen = -1e9
        self.pending_frames = 0
        self.last_cmd = (HOME_YAW, HOME_PITCH, 0.0, 0.0)
        self.last_fire_t = -1e9
        self.last_fire_target = -1
        self.shots = 0
        self.fire_flash = 0
        self.proc_ms = deque(maxlen=60)
        self.delay_ms = deque(maxlen=60)

    # ------------------------------------------------------------ 回调
    def on_image(self, msg):
        self.msg = msg

    def on_info(self, msg):
        self.K = np.array(msg.k, dtype=float).reshape(3, 3)
        if len(msg.d) >= 4:
            self.D = np.array(msg.d, dtype=float)

    def on_gimbal(self, msg):
        # 仿真的云台状态 20 Hz 更新、launcher_node 以 100 Hz 重复发布同一值：
        # 只有数值变化时才记为一个新采样，采样时刻取"首次收到"的时间，避免把旧值当成新值
        last = self.gimbal_hist[-1][1] if self.gimbal_hist else None
        if last is not None and last.yaw == msg.yaw and last.pitch == msg.pitch:
            return
        self.gimbal_hist.append((self.now(), msg))

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def gimbal_at(self, t):
        """取最接近 t 时刻的云台状态，并按实测角速度外推到 t。"""
        if not self.gimbal_hist:
            return None
        tg, g = min(self.gimbal_hist, key=lambda x: abs(x[0] - t))
        dt = max(-0.06, min(0.06, t - tg))
        return g.yaw + g.yaw_vel * dt, g.pitch + g.pitch_vel * dt, g

    def send(self, mode, yaw, pitch, yaw_vel=0.0, pitch_vel=0.0):
        m = VisionToGimbal()
        m.mode = int(mode)
        m.yaw = float(max(-config.YAW_LIMIT, min(config.YAW_LIMIT, yaw)))
        m.pitch = float(max(config.PITCH_MIN, min(config.PITCH_MAX, pitch)))
        m.yaw_vel, m.pitch_vel = float(yaw_vel), float(pitch_vel)
        self.pub.publish(m)

    # ------------------------------------------------------------ 主处理
    def step(self, msg):
        a = self.args
        t_img = stamp_to_sec(msg.header.stamp)
        t_arrive = self.now()
        self.delay_ms.append((t_arrive - t_img) * 1000)
        frame = image_to_bgr(msg)
        st = self.gimbal_at(t_img)
        if st is None:
            return frame
        yaw_img, pitch_img, gmsg = st
        speed = gmsg.bullet_speed if gmsg.bullet_speed > 0 else config.DEFAULT_BULLET_SPEED

        targets = self.det.detect(frame)
        pend = [t for t in targets if t.state == PENDING]
        center_g = None
        if pend:
            # 理论上只有一个待激活靶；若误检多个，取离上一次最近的
            if len(pend) > 1 and self.tracker.last_center is not None:
                last_cam = gimbal_point_to_cam(self.tracker.last_center, yaw_img, pitch_img)
                last_px = project(last_cam, self.K)
                if last_px is not None:
                    pend.sort(key=lambda t: np.linalg.norm(t.center - np.array(last_px)))
            tgt = pend[0]
            self.last_seen = t_img
            # 云台甩头（换靶时可达 3 rad/s）期间，图像与云台角之间几毫秒的时间差就会带来厘米级的
            # 坐标误差，这样的观测会污染轴心投票和相位展开 → 直接丢弃，保持上一条指令即可
            slewing = max(abs(gmsg.yaw_vel), abs(gmsg.pitch_vel)) > a.max_obs_rate
            pose = None if slewing else solve_plate_pose(tgt.image_points, tgt.object_points, self.K, self.D)
            if pose is not None and pose.reproj_err < 3.0:
                center_g = cam_point_to_gimbal(pose.tvec, yaw_img, pitch_img)
                normal_g = cam_vector_to_gimbal(pose.normal_cam, yaw_img, pitch_img)
                axes_g = np.stack([cam_vector_to_gimbal(pose.R[:, 0], yaw_img, pitch_img),
                                   cam_vector_to_gimbal(pose.R[:, 1], yaw_img, pitch_img)])
                prev_id = self.tracker.target_id
                self.tracker.update(t_img, center_g, normal_g, axes_g)
                if self.tracker.target_id != prev_id:
                    self.pending_frames = 0
                self.pending_frames += 1
        if not pend:
            self.pending_frames = 0

        # ---------------- 决策
        t_now = self.now()
        mode, fire_reason = 1, ""
        aim_point = None
        if center_g is not None:
            tr = self.tracker
            t_fire = t_now + a.latency
            if tr.ready:
                # 迭代：预测点 ↔ 飞行时间
                aim = solve_aim(center_g, speed)
                for _ in range(3):
                    aim_point = tr.predict_point(t_img, t_fire + aim.flight_time, center_g)
                    aim = solve_aim(aim_point, speed)
                dt = 0.02
                p2 = tr.predict_point(t_img, t_fire + aim.flight_time + dt, center_g)
                aim2 = solve_aim(p2, speed)
                yaw_vel = (aim2.yaw - aim.yaw) / dt
                pitch_vel = (aim2.pitch - aim.pitch) / dt
            else:
                # 机关在转但轴心还没投出来：先跟住当前靶，不开火
                aim_point = center_g
                aim = solve_aim(center_g, speed)
                yaw_vel = pitch_vel = 0.0
            cmd_yaw = aim.yaw + math.radians(a.yaw_bias)
            cmd_pitch = aim.pitch + math.radians(a.pitch_bias)
            self.last_cmd = (cmd_yaw, cmd_pitch, yaw_vel, pitch_vel)

            # 开火判据
            g_now = self.gimbal_at(t_now)
            err_yaw = cmd_yaw - g_now[0]
            err_pitch = cmd_pitch - g_now[1]
            tol = math.radians(a.fire_tol)
            age = tr.target_age(t_img)
            phase_in_switch = (age % SWITCH_INTERVAL) + (t_now - t_img) + a.latency + aim.flight_time
            checks = [
                (tr.ready, "predictor not ready"),
                (self.pending_frames >= 3, "track too short"),
                (abs(err_yaw) < tol and abs(err_pitch) < tol, "gimbal not on target"),
                (abs(g_now[2].yaw_vel - yaw_vel) < 0.3 and abs(g_now[2].pitch_vel - pitch_vel) < 0.3,
                 "gimbal speed mismatch"),
                (phase_in_switch < SWITCH_INTERVAL - 0.12, "target about to switch"),
                (tr.target_id != self.last_fire_target or t_now - self.last_fire_t > aim.flight_time + a.recheck,
                 "waiting result"),
                (t_now - self.last_fire_t > MIN_FIRE_INTERVAL, "fire rate limit"),
            ]
            fail = [r for ok, r in checks if not ok]
            if not fail and not a.no_fire:
                mode = 2
                self.last_fire_t = t_now
                self.last_fire_target = tr.target_id
                self.shots += 1
                self.fire_flash = 6
            fire_reason = fail[0] if fail else "FIRE"
            self.send(mode, cmd_yaw, cmd_pitch, yaw_vel, pitch_vel)
        elif t_img - self.last_seen > a.lost_time:
            self.send(1, HOME_YAW, HOME_PITCH)
            self.last_cmd = (HOME_YAW, HOME_PITCH, 0.0, 0.0)
            fire_reason = "searching"
        else:
            y, p, _, _ = self.last_cmd
            self.send(1, y, p)
            fire_reason = "hold"

        self.write_log(t_img, center_g, aim_point, mode, yaw_img, pitch_img)
        return self.draw(frame, targets, center_g, aim_point, yaw_img, pitch_img, fire_reason)

    # ------------------------------------------------------------ 日志 / 可视化
    def write_log(self, t, center_g, aim_point, mode, yaw, pitch):
        if self.csv is None:
            return
        tr = self.tracker
        m = tr.model
        row = [f"{t:.4f}", tr.target_id, f"{tr.psi:.5f}", m.kind, f"{m.speed(t):.4f}" if m.kind != "unknown" else "",
               f"{yaw:.5f}", f"{pitch:.5f}", f"{self.last_cmd[0]:.5f}", f"{self.last_cmd[1]:.5f}", mode]
        row += list(np.round(center_g, 4)) if center_g is not None else ["", "", ""]
        self.csv.writerow(row)

    def draw(self, frame, targets, center_g, aim_point, yaw, pitch, reason):
        vis = draw_targets(frame, targets)
        tr = self.tracker
        if tr.hub is not None:
            hp = project(gimbal_point_to_cam(tr.hub, yaw, pitch), self.K)
            if hp:
                cv2.drawMarker(vis, (int(hp[0]), int(hp[1])), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 18, 2)
                # 靶心轨迹圆
                pts = []
                for ang in np.linspace(0, 2 * math.pi, 60):
                    p = tr.hub + tr.radius * (math.cos(ang) * tr.u + math.sin(ang) * tr.v)
                    q = project(gimbal_point_to_cam(p, yaw, pitch), self.K)
                    if q:
                        pts.append((int(q[0]), int(q[1])))
                if len(pts) > 2:
                    cv2.polylines(vis, [np.array(pts)], True, (255, 0, 255), 1)
        if aim_point is not None:
            q = project(gimbal_point_to_cam(aim_point, yaw, pitch), self.K)
            if q:
                color = (0, 0, 255) if self.fire_flash > 0 else (255, 128, 0)
                cv2.circle(vis, (int(q[0]), int(q[1])), 10, color, 2)
                cv2.drawMarker(vis, (int(q[0]), int(q[1])), color, cv2.MARKER_CROSS, 26, 2)
        if self.fire_flash > 0:
            self.fire_flash -= 1
            put(vis, "FIRE", (1160, 40), (0, 0, 255), 1.0)
        y = 58
        put(vis, f"model: {tr.describe()}", (12, y)); y += 26
        put(vis, f"hub: {'locked' if tr.hub is not None else 'voting...'}  target#{tr.target_id} "
                 f"age {tr.target_age(self.now()) if tr.target_since else 0:.2f}s", (12, y)); y += 26
        put(vis, f"gimbal yaw {math.degrees(yaw):+.2f} pitch {math.degrees(pitch):+.2f}  "
                 f"cmd yaw {math.degrees(self.last_cmd[0]):+.2f} pitch {math.degrees(self.last_cmd[1]):+.2f}", (12, y)); y += 26
        put(vis, f"decision: {reason}   shots {self.shots}", (12, y),
            (0, 0, 255) if reason == "FIRE" else (0, 255, 255)); y += 26
        if self.proc_ms:
            put(vis, f"proc {np.mean(self.proc_ms):.1f} ms  img delay {np.mean(self.delay_ms):.1f} ms(sim)", (12, y)); y += 26
        if self.score is not None:
            s = self.score
            put(vis, f"[referee] score {s.total}  hits F{s.mode_hits[0]} R{s.mode_hits[1]} "
                     f"S{s.mode_hits[2]} B{s.mode_hits[3]}", (12, 700), (180, 255, 180))
        return vis


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--color", default="blue", choices=["blue", "red"])
    ap.add_argument("--topic", default="/camera/image_raw")
    ap.add_argument("--latency", type=float, default=0.02, help="指令下发到出球的额外延迟（s，仿真时间）")
    ap.add_argument("--fire-tol", type=float, default=1.0,
                    help="开火允许的云台角误差（度）；命中半径 0.1175 m @1.95 m ≈ 3.4°，留足余量")
    ap.add_argument("--recheck", type=float, default=0.15, help="同一靶两发之间等待结果的余量（s）")
    ap.add_argument("--lost-time", type=float, default=0.15, help="丢靶多久后回观察位（s）")
    ap.add_argument("--max-obs-rate", type=float, default=1.0,
                    help="云台角速度超过该值（rad/s）时不使用该帧观测")
    ap.add_argument("--yaw-bias", type=float, default=0.0, help="yaw 补偿（度）")
    ap.add_argument("--pitch-bias", type=float, default=0.0, help="pitch 补偿（度）")
    ap.add_argument("--no-fire", action="store_true", help="只跟踪不开火")
    ap.add_argument("--referee", action="store_true", help="画面叠加 /score（仅展示）")
    ap.add_argument("--record", help="保存调试视频（按仿真时间 30fps 重采样）")
    ap.add_argument("--log", help="保存逐帧 CSV 日志")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    init_ros()
    node = AutoAim(args)
    node.csv = None
    log_file = None
    if args.log:
        log_file = open(args.log, "w", newline="")
        node.csv = csv.writer(log_file)
        node.csv.writerow(["t", "target_id", "psi", "model", "model_speed", "yaw", "pitch",
                           "cmd_yaw", "cmd_pitch", "mode", "cx", "cy", "cz"])
    writer, next_video_t = None, None
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            msg, node.msg = node.msg, None
            if msg is None:
                continue
            t0 = time.perf_counter()
            vis = node.step(msg)
            node.proc_ms.append((time.perf_counter() - t0) * 1000)
            if args.record:
                t_img = stamp_to_sec(msg.header.stamp)
                if writer is None:
                    h, w = vis.shape[:2]
                    writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
                    next_video_t = t_img
                if t_img < next_video_t - 1.0:   # 仿真被 reset，时间回退
                    next_video_t = t_img
                while t_img >= next_video_t:
                    writer.write(vis)
                    next_video_t += 1.0 / 30
            if not args.no_show:
                cv2.imshow("Task4 rune auto-aim", vis)
                if cv2.waitKey(1) in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if writer:
            writer.release()
        if log_file:
            log_file.close()
        node.get_logger().info(f"共发射 {node.shots} 发")
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
