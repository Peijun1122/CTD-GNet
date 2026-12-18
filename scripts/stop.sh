#!/usr/bin/env bash
# Stop the scheduler started by scripts/run.sh (launch.py) and all of its workers. Finished runs are kept; the
# same run.sh command continues later.
#
#   bash scripts/stop.sh
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
PID=$(cat logs/launch.pid 2>/dev/null)
# only if that process is still the scheduler of this repository (a stale PID may belong to another program)
if [ -n "$PID" ] && ps -o args= -p "$PID" 2>/dev/null | grep -qF "$ROOT/launch.py" \
   && kill -TERM -- -"$PID" 2>/dev/null; then
  echo "stopped process group $PID"
  sleep 3
  kill -KILL -- -"$PID" 2>/dev/null
else
  # fallback: the scheduler of this repository (by command line), then its worker processes (its children only,
  # listed before the scheduler stops; stopping the scheduler first keeps it from restarting them)
  for P in $(pgrep -f "$ROOT/launch.py"); do
    KIDS=$(pgrep -P "$P")
    kill -TERM "$P" 2>/dev/null && echo "stopped launch.py (PID $P)"
    [ -n "$KIDS" ] && kill -TERM $KIDS 2>/dev/null && echo "stopped its worker processes"
  done
fi
rm -f logs/launch.pid
sleep 2
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | grep -q . \
  && echo "processes still on the GPUs:" && nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
exit 0
