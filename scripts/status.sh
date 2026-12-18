#!/usr/bin/env bash
# Progress of the training and evaluation phases, GPU load, the last lines of the scheduler log and the number of
# failed tasks. The progress lines come from launch.py --status: finished / total tasks of each phase of stages
# 1-6, stage by stage (efficiency and summary run at the end of launch.py and have no tasks).
#
#   bash scripts/status.sh                                  # every phase ('all', as bash scripts/run.sh)
#   bash scripts/status.sh --phases baselines search        # selected phases (any option of launch.py)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
if [ -f logs/launch.pid ] && kill -0 "$(cat logs/launch.pid)" 2>/dev/null; then
  echo "scheduler running (PID $(cat logs/launch.pid))"
else
  echo "scheduler not running"
fi
python "$ROOT/launch.py" --status "$@"
echo
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv
echo
tail -n 8 logs/launch.log 2>/dev/null
if [ -s logs/failed_tasks.log ]; then
  echo
  echo "failed tasks: $(grep -c '^###' logs/failed_tasks.log) (see $ROOT/logs/failed_tasks.log)"
fi
exit 0
