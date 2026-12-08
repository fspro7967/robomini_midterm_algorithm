# 本仓库运行环境（zsh）：ROS 2 + 仿真工作区 + 本仓库 Python 路径
#   source scripts/env.zsh
_repo="$(cd "$(dirname "${(%):-%x}")/.." && pwd)"
source "$_repo/robomini_sim/scripts/env.zsh"
export PYTHONPATH="$_repo${PYTHONPATH:+:$PYTHONPATH}"
unset _repo
