#!/bin/bash
# Runs the jobs of queue_<GPU>.txt one after the other on one GPU: training, then validation scores of ema.pt and best.pt.
# Queue line: <name> | <options of train.py>. Two GPUs may list the same job; the first one to reach it claims it.
# Waits until no other user has a process on the GPU and MINFREE MiB are free. A job that fails, or writes no log for 25 min,
# is resumed from last.pt, at most 3 times. State is kept in $WORK (default runs/brats).
# Usage: DATA=data/data_brats bash brats/runner.sh <GPU>     (normally started by watchdog.sh)
HERE=$(cd "$(dirname "$0")" && pwd); G=${1:?GPU index}; PY=${PY:-python}; DATA=$(readlink -f "${DATA:?data root}")
WORK=${WORK:-$HERE/../runs/brats}; mkdir -p "$WORK" && cd "$WORK" || exit 1
mkdir -p log ckpt done eval claim; ME=$(id -u)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
exec 9> log/runner_$G.lock; flock -n 9 || { echo "runner $G is already running"; exit 0; }

say(){ echo "$(date '+%F %T') [gpu$G] $*" | tee -a watchdog.log; }
others(){ for p in $(nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader); do
  u=$(stat -c %u /proc/$p 2>/dev/null); [ -n "$u" ] && [ "$u" != "$ME" ] && echo $p; done; }
free_mb(){ nvidia-smi -i $G --query-gpu=memory.free --format=csv,noheader,nounits; }
wait_gpu(){ local n=0; while [ -n "$(others)" ] || [ "$(free_mb)" -lt ${MINFREE:-14000} ]; do
  [ $((n % 12)) = 0 ] && say "waiting for the GPU: $(free_mb) MiB free"; n=$((n+1)); sleep 300; done; }
claim(){ if mkdir claim/$1 2>/dev/null; then echo $G > claim/$1/gpu; return 0; fi; sleep 1; [ "$(cat claim/$1/gpu 2>/dev/null)" = "$G" ]; }
watch(){ # <pid> <log>: stops our own process group when the log has not changed for 25 min
  while kill -0 $1 2>/dev/null; do sleep 20
    if [ $(( $(date +%s) - $(stat -c %Y $2) )) -gt 1500 ]; then
      say "no log for 25 min, stopping $1"; kill -TERM -- -$1; sleep 20; kill -KILL -- -$1 2>/dev/null; fi; done; }
run(){ local L=$1; shift; touch $L; setsid "$@" >> $L 2>&1 9>&- & local P=$!; echo $P > log/pid_$G; watch $P $L; wait $P; }

# a job left by a previous runner on this GPU: wait for it instead of starting it twice
O=$(cat log/pid_$G 2>/dev/null); ADOPT=""
if [ -n "$O" ] && [ "$(stat -c %u /proc/$O 2>/dev/null)" = "$ME" ] && grep -qa "$HERE/train.py" /proc/$O/cmdline 2>/dev/null; then
  ADOPT=$(tr '\0' '\n' < /proc/$O/cmdline | grep -A1 '^--name$' | tail -1); say "job $ADOPT ($O) is still running, waiting for it"
  watch $O log/$ADOPT.log
fi

while IFS='|' read -r NAME ARGS <&3; do
  NAME=$(echo $NAME); [ -z "$NAME" ] || [ "${NAME:0:1}" = "#" ] && continue
  T=$(cat log/$NAME.tries 2>/dev/null || echo 0)
  while [ ! -f done/$NAME ] && [ $T -le 3 ]; do
    wait_gpu; [ -f done/$NAME ] && break
    claim $NAME || { say "$NAME is claimed by another GPU, skipped"; continue 2; }
    say "start $NAME (attempt $((T+1)))"
    if run log/$NAME.log $PY "$HERE/train.py" --name $NAME --data "$DATA" --out ckpt $ARGS; then ok=1
      D=$(dirname "$(ls ckpt/$NAME/*/ema.pt | head -1)")
      for w in ema best; do
        [ -f eval/${NAME}_$w.csv ] || run log/$NAME.log $PY "$HERE/eval.py" $D/$w.pt eval/${NAME}_$w.csv "$DATA" val || ok=0; done
    else ok=0; fi
    if [ $ok = 1 ]; then touch done/$NAME; say "done $NAME: $(grep EVAL_DONE log/$NAME.log | tail -2 | tr '\n' ' ')"
    else T=$((T+1)); echo $T > log/$NAME.tries; say "failed $NAME ($T): $(tail -n 2 log/$NAME.log | tr '\n' ' ' | cut -c1-300)"; sleep 120; fi
  done; [ -f done/$NAME ] || say "giving up $NAME"
done 3< "${QUEUE:-$HERE/queue_$G.txt}"
touch done/ALL_$G; say "queue finished"
