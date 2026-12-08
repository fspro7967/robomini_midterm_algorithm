#!/usr/bin/env python3
"""裁判信息监视器（仅评估/演示用，不参与任何算法决策）。

订阅 /rune/hit、/score、/rune/state，打印每次命中事件和各阶段有效命中数，
运行结束时输出命中率统计：

    python3 tools/score_monitor.py            # Ctrl+C 结束并打印汇总
    python3 tools/score_monitor.py --log output/hits.csv
"""

import argparse
import os
import sys
import time

import rclpy
from rclpy.node import Node

from robomini_interfaces.msg import GimbalToVision, RuneHit, RuneState, ScoreBoard

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rune_aim.ros_utils import init_ros  # noqa: E402

MODES = ["fixed", "random_fixed", "small", "big"]


class Monitor(Node):
    def __init__(self, log_path):
        super().__init__("score_monitor")
        self.score = None
        self.state = None
        self.fired = None
        self.fired0 = None
        self.hits = []
        self.log = open(log_path, "w") if log_path else None
        if self.log:
            self.log.write("wall_time,sim_stamp,mode,target,valid,was_pending,score\n")
        self.create_subscription(RuneHit, "/rune/hit", self.on_hit, 50)
        self.create_subscription(ScoreBoard, "/score", lambda m: setattr(self, "score", m), 5)
        self.create_subscription(RuneState, "/rune/state", self.on_state, 5)
        self.create_subscription(GimbalToVision, "/gimbal_to_vision", self.on_gimbal, 5)
        self.create_timer(2.0, self.report)

    def on_gimbal(self, m):
        if self.fired0 is None:
            self.fired0 = m.bullet_count
        self.fired = (m.bullet_count - self.fired0) & 0xFFFF

    def on_state(self, m):
        if self.state is None or m.mode != self.state.mode or m.round != self.state.round:
            self.get_logger().info(f"==== 阶段: {m.mode} (round {m.round}) ====")
        self.state = m

    def on_hit(self, m):
        mode = self.state.mode if self.state else "?"
        self.hits.append((mode, m.valid))
        tag = "有效命中" if m.valid else ("打中非待激活靶" if not m.was_pending else "无效发射")
        self.get_logger().info(f"[{mode}] 靶 {m.target}: {tag} +{m.score}")
        if self.log:
            st = m.stamp.sec + m.stamp.nanosec * 1e-9
            self.log.write(f"{time.time():.3f},{st:.3f},{mode},{m.target},{int(m.valid)},{int(m.was_pending)},{m.score}\n")
            self.log.flush()

    def report(self):
        if self.score is None:
            return
        s = self.score
        hits = " ".join(f"{n}={h}" for n, h in zip(MODES, s.mode_hits))
        self.get_logger().info(f"总分 {s.total}  有效命中 [{hits}]  本次发弹 {self.fired}")

    def summary(self):
        valid = sum(v for _, v in self.hits)
        print("\n======== 汇总 ========")
        print(f"发弹 {self.fired}，打中靶 {len(self.hits)} 次，其中有效 {valid} 次")
        if self.fired:
            print(f"有效命中率 = {valid}/{self.fired} = {100.0 * valid / self.fired:.1f}%")
        if self.score is not None:
            print("各阶段有效命中:", dict(zip(MODES, self.score.mode_hits)), " 总分:", self.score.total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", help="命中事件 CSV 输出路径")
    args = ap.parse_args()
    init_ros()
    node = Monitor(args.log)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.summary()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
