#!/bin/bash
# usage: gpu_wait.sh <max MiB used>: return once GPU memory used stays below it for 3 checks in a row (1 min apart).
# Other projects on this machine also use the GPU (12-13 04:09 act_cs_v1 crashed with "CUDA error: unknown error").
n=0; shown=0
while [ $n -lt 3 ]; do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  if [ "$u" -lt "$1" ]; then n=$((n+1)); else n=0; [ $shown = 0 ] && echo "$(date '+%F %T') GPU busy ($u MiB >= $1), waiting" && shown=1; fi
  sleep 60
done
