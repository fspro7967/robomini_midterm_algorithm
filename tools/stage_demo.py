#!/usr/bin/env python3
"""逐阶段演示编排（录视频用）：依次把机关切到各阶段，等自瞄打满 5 个有效命中后切下一个。

只调用仿真的调试服务 /rune/set_mode 并读取 /score 计数做编排与统计，自瞄算法本身完全不读这些。
建议仿真以 auto_advance:=false 启动，这样每个阶段打完会停住，由本脚本切换：

    ros2 launch robomini_sim sim.launch.py auto_advance:=false gui:=true
    python3 Task4_autoaim.py --referee --record output/task4_stages.mp4      # 另一个终端
    python3 tools/stage_demo.py                                                # 再一个终端
"""

import argparse
import os
import sys
import time

import rclpy
from rclpy.node import Node

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robomini_interfaces.msg import GimbalToVision, ScoreBoard  # noqa: E402
from robomini_interfaces.srv import SetRuneMode  # noqa: E402
from rune_aim.ros_utils import init_ros  # noqa: E402

MODES = ["fixed", "random_fixed", "small", "big"]
NAMES = {"fixed": "① 固定靶", "random_fixed": "② 随机固定靶", "small": "③ 小能量机关", "big": "④ 大能量机关"}


class Demo(Node):
    def __init__(self):
        super().__init__("stage_demo")
        self.score = None
        self.count = None
        self.create_subscription(ScoreBoard, "/score", lambda m: setattr(self, "score", m), 5)
        self.create_subscription(GimbalToVision, "/gimbal_to_vision", lambda m: setattr(self, "count", m.bullet_count), 5)
        self.cli = self.create_client(SetRuneMode, "/rune/set_mode")

    def wait(self, cond, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            if cond():
                return True
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=MODES, choices=MODES)
    ap.add_argument("--timeout", type=float, default=90.0, help="每阶段最长等待（墙钟秒）")
    ap.add_argument("--pause", type=float, default=2.0, help="阶段之间停顿（s）")
    args = ap.parse_args()
    init_ros()
    n = Demo()
    if not n.cli.wait_for_service(timeout_sec=10.0) or not n.wait(lambda: n.score is not None and n.count is not None, 10):
        print("仿真未就绪：找不到 /rune/set_mode 或 /score")
        return
    results = []
    try:
        for mode in args.stages:
            idx = MODES.index(mode)
            base_hits = n.score.mode_hits[idx]
            base_shots = n.count
            req = SetRuneMode.Request()
            req.mode, req.a, req.omega = mode, 0.0, 0.0
            fut = n.cli.call_async(req)
            n.wait(lambda: fut.done(), 5)
            print(f"\n==== {NAMES[mode]} 开始 ==== {fut.result().message if fut.result() else ''}")
            t0 = time.time()
            ok = n.wait(lambda: n.score.mode_hits[idx] - base_hits >= 5, args.timeout)
            hits = n.score.mode_hits[idx] - base_hits
            shots = (n.count - base_shots) & 0xFFFF
            dt = time.time() - t0
            print(f"==== {NAMES[mode]} {'完成' if ok else '超时'}：有效命中 {hits}/5，发弹 {shots}，用时 {dt:.1f} s（墙钟）")
            results.append((mode, ok, hits, shots, dt))
            n.wait(lambda: False, args.pause)
    except KeyboardInterrupt:
        pass
    print("\n======== 逐阶段结果 ========")
    for mode, ok, hits, shots, dt in results:
        print(f"{NAMES[mode]:<10} {'PASS' if ok else 'FAIL'}  命中 {hits}/5  发弹 {shots}  用时 {dt:.1f}s")
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
