"""ROS 消息工具（只在节点脚本中导入，核心算法不依赖 ROS）。"""

import cv2
import numpy as np


def image_to_bgr(msg) -> np.ndarray:
    """sensor_msgs/Image → BGR numpy（不依赖 cv_bridge，避免 Python 版本不匹配问题）。"""
    enc = msg.encoding.lower()
    channels = 1 if enc in ("mono8", "8uc1") else (4 if enc in ("rgba8", "bgra8") else 3)
    arr = np.frombuffer(msg.data, np.uint8)
    arr = arr.reshape(msg.height, msg.step)[:, : msg.width * channels].reshape(msg.height, msg.width, channels)
    if enc == "rgb8":
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if enc == "rgba8":
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    if enc == "bgra8":
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    if channels == 1:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return arr.copy()


def stamp_to_sec(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def init_ros():
    """初始化 rclpy，并把 SIGINT/SIGTERM 统一转成 KeyboardInterrupt。

    rclpy 自带的信号处理会在 Ctrl+C 时直接关掉 context，导致 spin_once 抛 RCLError、
    视频文件来不及收尾；这里自己接管信号，保证 finally 里能正常释放 VideoWriter。
    """
    import signal

    import rclpy
    from rclpy.signals import SignalHandlerOptions

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)

    def _raise(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _raise)
    signal.signal(signal.SIGTERM, _raise)
