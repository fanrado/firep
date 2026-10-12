#!/bin/bash
# Print "cuda:N" for the GPU with the fewest compute processes (ties: least
# memory).  A short random wait spreads simultaneous starts; a lock serialises
# the choice, and the caller's CUDA context is given a moment to appear.
sleep "0.$((RANDOM % 10))"
exec 9>"${TMPDIR:-/tmp}/wrfp-pickgpu.lock"
flock 9
best=$(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits | \
  while IFS=', ' read -r idx uuid mem; do
    n=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$uuid")
    echo "$n $mem $idx"
  done | sort -n -k1,1 -k2,2 | head -1 | awk '{print $3}')
echo "cuda:$best"
# hold the lock while the caller starts using the device
( sleep 15; ) >/dev/null 2>&1 &
