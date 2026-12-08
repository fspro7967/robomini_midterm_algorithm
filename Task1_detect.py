#!/usr/bin/env python3
"""任务一：识别能量机关"待激活"与"已激活"两种灯效，并在图像中标注识别结果。

输入源四选一：
    python3 Task1_detect.py --image samples/*.png          # 离线图片（无需 ROS）
    python3 Task1_detect.py --video demo.mp4               # 离线视频（无需 ROS）
    python3 Task1_detect.py --camera 0                     # USB 相机（无需 ROS，同任务二）
    python3 Task1_detect.py --ros                          # 仿真相机 /camera/image_raw

常用选项：--color red 识别红方灯；--save out_dir/ 保存标注结果；--mask 同时显示二值图。
按 q / Esc 退出，图片模式下按任意键切换下一张。
"""

import argparse
import glob
import os
import sys
import time

import cv2

from rune_aim.detector import DetectorParams, RuneDetector, draw_targets, PENDING


def annotate(det, frame, show_mask):
    t0 = time.perf_counter()
    targets = det.detect(frame)
    dt = (time.perf_counter() - t0) * 1000.0
    vis = draw_targets(frame.copy(), targets)
    cv2.putText(vis, f"detect {dt:.1f} ms", (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if show_mask and det.last_mask is not None:
        cv2.imshow("mask", det.last_mask)
    return vis, targets


def print_targets(tag, targets):
    s = ", ".join(f"{t.state}@({t.center[0]:.0f},{t.center[1]:.0f})" for t in targets)
    print(f"[{tag}] {len(targets)} targets: {s}")


def run_images(det, paths, args):
    for path in paths:
        frame = cv2.imread(path)
        if frame is None:
            print("无法读取", path)
            continue
        vis, targets = annotate(det, frame, args.mask)
        print_targets(os.path.basename(path), targets)
        if args.save:
            os.makedirs(args.save, exist_ok=True)
            cv2.imwrite(os.path.join(args.save, "det_" + os.path.basename(path)), vis)
        if not args.no_show:
            cv2.imshow("Task1 rune lights", vis)
            if cv2.waitKey(0) in (ord("q"), 27):
                break


def run_capture(det, cap, args):
    writer = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        vis, _ = annotate(det, frame, args.mask)
        if args.save:
            if writer is None:
                os.makedirs(args.save, exist_ok=True)
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(os.path.join(args.save, "task1_det.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
            writer.write(vis)
        cv2.imshow("Task1 rune lights", vis)
        if cv2.waitKey(1) in (ord("q"), 27):
            break
    if writer:
        writer.release()


def run_ros(det, args):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    from rune_aim.ros_utils import image_to_bgr, init_ros

    class Task1Node(Node):
        def __init__(self):
            super().__init__("task1_detect")
            self.frame = None
            self.create_subscription(Image, args.topic, self.on_image, qos_profile_sensor_data)

        def on_image(self, msg):
            self.frame = image_to_bgr(msg)

    init_ros()
    node = Task1Node()
    writer = None
    last_print = 0.0
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            if node.frame is None:
                continue
            frame, node.frame = node.frame, None
            vis, targets = annotate(det, frame, args.mask)
            if time.time() - last_print > 1.0:
                print_targets("ros", targets)
                last_print = time.time()
            if args.save:
                if writer is None:
                    os.makedirs(args.save, exist_ok=True)
                    h, w = vis.shape[:2]
                    writer = cv2.VideoWriter(os.path.join(args.save, "task1_ros.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
                writer.write(vis)
            if not args.no_show:
                cv2.imshow("Task1 rune lights", vis)
                if cv2.waitKey(1) in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if writer:
            writer.release()
        node.destroy_node()
        rclpy.shutdown()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", nargs="+", help="图片路径（支持通配符）")
    src.add_argument("--video", help="视频文件")
    src.add_argument("--camera", type=int, help="相机编号")
    src.add_argument("--ros", action="store_true", help="订阅 ROS 图像话题")
    ap.add_argument("--topic", default="/camera/image_raw")
    ap.add_argument("--color", default="blue", choices=["blue", "red"])
    ap.add_argument("--save", help="保存标注结果的目录")
    ap.add_argument("--mask", action="store_true", help="显示二值图")
    ap.add_argument("--no-show", action="store_true", help="不弹窗（批处理用）")
    args = ap.parse_args()

    det = RuneDetector(DetectorParams(color=args.color))
    if args.image:
        paths = sorted(p for pat in args.image for p in glob.glob(pat))
        run_images(det, paths, args)
    elif args.video:
        run_capture(det, cv2.VideoCapture(args.video), args)
    elif args.camera is not None:
        cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
        if not cap.isOpened():
            sys.exit("无法打开相机")
        run_capture(det, cap, args)
    else:
        run_ros(det, args)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
