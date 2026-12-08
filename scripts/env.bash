# 本仓库运行环境（bash）：ROS 2 + 仿真工作区 + 本仓库 Python 路径
#   source scripts/env.bash
_repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for _d in lyrical jazzy rolling kilted; do
  if [[ -f "/opt/ros/$_d/setup.bash" ]]; then source "/opt/ros/$_d/setup.bash"; break; fi
done
source "$_repo/robomini_sim/ros2_ws/install/setup.bash"
export PYTHONPATH="$_repo${PYTHONPATH:+:$PYTHONPATH}"
unset _repo _d
