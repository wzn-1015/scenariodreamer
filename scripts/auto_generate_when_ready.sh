#!/usr/bin/env bash
# 等待 LDM 权重下载完成后，自动用预训练模型生成场景图。
# 由后台守护进程调用；也可手动执行：bash scripts/auto_generate_when_ready.sh
set -u

CKPT="D:/scenario-dreamer/checkpoints/scenario_dreamer_ldm_large_waymo/last.ckpt"
EXPECTED=13068645146
LOG="D:/scenario-dreamer/checkpoints/auto_generate.log"

log() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG"; }

log "watcher started, waiting for checkpoint ($EXPECTED bytes)"
for i in $(seq 1 3000); do
  if [ -f "$CKPT" ]; then
    sz=$(stat -c %s "$CKPT" 2>/dev/null || echo 0)
    if [ "$sz" -eq "$EXPECTED" ]; then
      log "checkpoint complete ($sz bytes)"
      break
    fi
  fi
  sleep 60
done

sz=$(stat -c %s "$CKPT" 2>/dev/null || echo 0)
if [ "$sz" -ne "$EXPECTED" ]; then
  log "ABORT: checkpoint size $sz != $EXPECTED"
  exit 1
fi

export PYTHONPATH="D:\\scenario-dreamer"
export PROJECT_ROOT="D:/scenario-dreamer"
export SCRATCH_ROOT="D:/scenario-dreamer"
export DATASET_ROOT="D:/scenario-dreamer"
export MPLBACKEND=Agg
export WANDB_MODE=disabled
PY="D:/download_software/3anaconda/envs/scenario-dreamer/python.exe"

cd /d/scenario-dreamer || exit 1
log "running initial_scene generation"
"$PY" eval.py \
  "hydra.run.dir=D:/scenario-dreamer/slurm_logs/gen" \
  dataset_name=waymo \
  model_name=ldm \
  ldm.eval.mode=initial_scene \
  ldm.model.num_l2l_blocks=3 \
  ldm.eval.run_name=scenario_dreamer_ldm_large_waymo \
  ldm.model.autoencoder_run_name=scenario_dreamer_autoencoder_waymo \
  ldm.eval.num_samples=12 \
  ldm.eval.batch_size=1 \
  ldm.eval.visualize=True \
  ldm.eval.cache_samples=True >> "$LOG" 2>&1
log "generation exit=$?"
