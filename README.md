# robomini_midterm_algorithm

ROBOMINI 2027 机甲杯 · 中期考核（算法方向）：能量机关识别、位姿解算与仿真自瞄。

| 题目 | 入口 | 结果 |
|---|---|---|
| 1. 识别"待激活 / 已激活"灯效并标注 | `Task1_detect.py` | 逐靶状态识别准确率 99.79% |
| 2. 调用相机实时显示 | `Task2_Cam.py` | ✅ |
| 3. 待激活靶位姿 + 枪管所需转角 | `Task3_pose.py` | 靶心误差 < 15 mm，单发验证命中 |
| 4. 仿真中击打四阶段能量机关 | `Task4_autoaim.py` | 四阶段全过，142 发 142 中 |

- 技术文档：[docs/技术文档.md](docs/技术文档.md)
- 展示 / 录视频指南：[docs/展示指南.md](docs/展示指南.md)

## 快速开始

```bash
git clone --recursive https://github.com/fspro7967/robomini_midterm_algorithm.git
cd robomini_midterm_algorithm
robomini_sim/scripts/build.sh          # 首次：编译仿真（Gazebo 插件 + ROS 2 工作区）
source scripts/env.zsh                 # 或 source scripts/env.bash

ros2 launch robomini_sim sim.launch.py gui:=true      # 终端 1：仿真
python3 Task4_autoaim.py --referee                    # 终端 2：自瞄
python3 tools/score_monitor.py                        # 终端 3：命中统计（可选）
```

离线（无需 ROS）：

```bash
python3 Task1_detect.py --image samples/*.png
python3 -m pytest -q tests
```

## 依赖

Python 3、OpenCV 4、NumPy；ROS 2 Lyrical / Jazzy；Gazebo Jetty / Harmonic。
核心算法在 `rune_aim/`，不依赖 ROS。

## 目录

```
Task1_detect.py / Task2_Cam.py / Task3_pose.py / Task4_autoaim.py   各题入口
rune_aim/      detector（识别） geometry（PnP/弹道） predictor（跟踪预测） config（几何常量）
tools/         评估与演示（会读裁判真值，只用于评估，不参与算法）
tests/         预测器单元测试
docs/          技术文档、展示指南、插图与原始数据
samples/       仿真截帧
robomini_sim/  仿真平台（submodule，含两处 Lyrical 兼容 / 卡死修复）
```
