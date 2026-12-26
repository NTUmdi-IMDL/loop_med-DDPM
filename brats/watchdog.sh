#!/bin/bash
# Starts runner.sh for each GPU and checks every 10 min that it is alive; stops when all queues are finished.
# Progress and errors are written to $WORK/watchdog.log. To add jobs after the end: extend the queue, remove done/ALL_<GPU>.
# Usage: DATA=data/data_brats nohup bash brats/watchdog.sh <GPU...> > /dev/null 2>&1 &
HERE=$(cd "$(dirname "$0")" && pwd); export DATA=$(readlink -f "${DATA:?data root}") WORK=${WORK:-$HERE/../runs/brats}
mkdir -p "$WORK/log" "$WORK/done"; export WORK=$(readlink -f "$WORK"); cd "$WORK" || exit 1
exec 8> log/watchdog.lock; flock -n 8 || { echo "watchdog is already running"; exit 0; }
while :; do left=0
  for g in "$@"; do [ -f done/ALL_$g ] && continue; left=1
    if flock -n log/runner_$g.lock true; then
      echo "$(date '+%F %T') [watchdog] starting runner $g" >> watchdog.log
      setsid nohup bash "$HERE/runner.sh" $g >> log/runner_$g.out 2>&1 8>&- < /dev/null &
    fi
    n=$(grep "\[gpu$g\] start" watchdog.log | tail -1 | sed 's/.*start \([^ ]*\) .*/\1/')
    [ -n "$n" ] && echo "$(date '+%F %T') [watchdog] gpu$g $n | $(tail -n 1 log/$n.log | cut -c1-170) | errors $(grep -ciE 'not finite|out of memory|Traceback' log/$n.log) | disk free $(df -h --output=avail . | tail -1)" >> watchdog.log
  done; [ $left = 0 ] && break; sleep 600; done
