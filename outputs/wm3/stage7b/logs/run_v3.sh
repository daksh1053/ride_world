#!/bin/bash
# Stage 7b, part 3: a 105M driver policy with the richer v3 view (world/wm3/drivers2.py, feature
# version 3), trained on the shared 'audio' server, GPU 1, within ~8-10 GB. Restarts from the last
# saved round after a crash.
cd ~/daksh_ride_world
export CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
export DRV2_GPU_FRAC=${DRV2_GPU_FRAC:-0.04}      # per worker: 0.04 x 80 GB = 3.2 GB cap (2.2 GB: SF branch rollouts looped on OOM at chunk 1)
export DRV2_GPU_FRAC_MAIN=${DRV2_GPU_FRAC_MAIN:-0.062}   # learner: 5 GB (105M weights + Adam + activations)
export DRV2_REUSE_EVAL0=1                         # a restart keeps the 3 h round-0 evaluation
ITERS=30
run() {  # tag chunk args...
  tag=$1; chunk=$2; shift 2
  for try in $(seq 1 30); do
    done_it=$(tail -n +2 outputs/wm3/stage7b/train_$tag.csv 2>/dev/null | wc -l)
    [ "$done_it" -ge $ITERS ] && return 0
    res=""; [ -f data/wm3_models/$tag.pt ] && [ "$done_it" -ge 1 ] && res="--resume"
    echo "== $(date) $tag attempt $try $res (rounds done $done_it)" >> outputs/wm3/stage7b/logs/42_$tag.log
    DRV2_CHUNK=$chunk venv/bin/python scripts/42_wm3_driver2_grpo.py --tag $tag --iters $ITERS --feat 3 \
      --policy-device cuda --learn-device cuda $res "$@" >> outputs/wm3/stage7b/logs/42_$tag.log 2>&1
    sleep 30
  done
}
run drv3_100m 8,4 --hidden 1024 --layers 8 --heads 16 --lr 1e-4 --target-kl 0.03 --workers 1 1
