"""rune_aim —— ROBOMINI 2027 机甲杯能量机关自瞄算法（中期考核，算法方向）。

模块划分（核心模块均不依赖 ROS，可离线单测）：

* :mod:`rune_aim.config`      几何/相机/弹道常量（全部来自仿真模型文件并经实测核对）
* :mod:`rune_aim.detector`    任务一：灯条分割 → 成组 → "待激活 / 已激活" 判别与标注
* :mod:`rune_aim.geometry`    任务三：PnP 位姿解算、相机→云台坐标变换、弹道与瞄准转角
* :mod:`rune_aim.predictor`   任务四：机关轴心估计、转角跟踪、匀速 / 正弦速度拟合与预测
* :mod:`rune_aim.ros_utils`   ROS 图像消息 ↔ numpy 转换（仅节点脚本使用）
"""

__version__ = "1.0.0"
