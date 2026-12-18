#!/usr/bin/env bash
# Start the experiments of the paper (launch.py) in the background; they keep running after the terminal or the
# SSH session is closed. A task whose result file exists is skipped, so the same command continues a stopped run.
#
#   bash scripts/run.sh                          # every phase ('all'): all results of the paper
#   bash scripts/run.sh baselines search         # selected phases only (names as in launch.py --phases)
#   WORKERS=21 bash scripts/run.sh               # GPU worker processes (default: 7 per GPU, at most half of the
#                                                #   CPU cores available to this machine, at least 1)
#   GPUS=2 bash scripts/run.sh                   # default: the GPUs of CUDA_VISIBLE_DEVICES, else all that
#                                                #   nvidia-smi lists
#   CPU_WORKERS=8 bash scripts/run.sh            # processes for the SVM / random-forest baselines (default 3)
#   EXTRA="--datasets seed4" bash scripts/run.sh baselines   # further options of launch.py
#
# progress: tail -f logs/launch.log     status: bash scripts/status.sh     stop: bash scripts/stop.sh
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
if [ -f logs/launch.pid ] && kill -0 "$(cat logs/launch.pid)" 2>/dev/null; then
  echo "already running (PID $(cat logs/launch.pid)); stop it first with bash $ROOT/scripts/stop.sh"
  exit 1
fi
PHASES=${*:-all}
mkdir -p logs
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then          # only the GPUs this shell may use
  NGPU=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
else
  NGPU=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')  # GPU lines only, not the MIG devices listed below them
fi
[ "$NGPU" -ge 1 ] 2>/dev/null || NGPU=1
GPUS=${GPUS:-$NGPU}
# CPU cores this process may use (cgroup quota of a container), which can be far fewer than the host's cores
CORES=$(python -c "
import os
try:
    a, b = open('/sys/fs/cgroup/cpu.max').read().split()
    print(int(a) // int(b) if a != 'max' else os.cpu_count())
except Exception:
    try:
        a = int(open('/sys/fs/cgroup/cpu/cpu.cfs_quota_us').read())
        b = int(open('/sys/fs/cgroup/cpu/cpu.cfs_period_us').read())
        print(a // b if a > 0 else os.cpu_count())
    except Exception:
        print(os.cpu_count())")
MAXW=$(( CORES / 2 ))                                # 2 threads per worker
[ "$MAXW" -ge 1 ] 2>/dev/null || MAXW=1              # a quota below 2 cores still gets one worker
DEFW=$(( 7 * GPUS < MAXW ? 7 * GPUS : MAXW ))
WORKERS=${WORKERS:-$DEFW}
echo "===== $(date '+%F %T') start: phases $PHASES | $GPUS GPUs, $WORKERS GPU workers, CPU quota $CORES cores" \
  >> logs/launch.log
# setsid: own process group, so stop.sh can stop the scheduler together with all its workers
setsid nohup python "$ROOT/launch.py" --gpus "$GPUS" --workers "$WORKERS" \
  --cpu_workers "${CPU_WORKERS:-3}" --phases $PHASES ${EXTRA:-} >> logs/launch.log 2>&1 < /dev/null &
PID=$!
echo $PID > logs/launch.pid
echo "started (PID $PID), phases: $PHASES, $GPUS GPUs, $WORKERS GPU workers (CPU quota $CORES cores)"
echo "progress: tail -f $ROOT/logs/launch.log"
