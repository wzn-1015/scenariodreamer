#!/usr/bin/env bash
# 被动守候：每 30 分钟用 1 个 8 字节 Range 请求轻探测 Google 配额，
# 一旦放行就以低速率续传剩余分块；全部分块到齐后拼接 + 校验 SHA256 + 跑完整生成流程。
set -u
export PROJECT_ROOT="D:/scenario-dreamer"
export SCRATCH_ROOT="D:/scenario-dreamer"
export DATASET_ROOT="D:/scenario-dreamer"
export PYTHONPATH="D:\\scenario-dreamer"
export MPLBACKEND=Agg
export WANDB_MODE=disabled

ROOT=/d/scenario-dreamer
CKPT=$ROOT/checkpoints/scenario_dreamer_ldm_large_waymo
FID=1y0sk368HeYgRa8_AGdbsFwSHTa_7eeJR
TOTAL=13068645146
SHA=06a1a65e9949f55c3398aeadacde388b03a6705f2661bc273cf43e7319de4cd5
PY3=C:/Users/lenovo/.workbuddy/binaries/python/versions/3.13.12/python.exe
PYCONDA=/d/download_software/3anaconda/envs/scenario-dreamer/python.exe
LOG=$ROOT/checkpoints/passive.log

log() { echo "[$(date +%m-%d\ %H:%M:%S)] $*" >> "$LOG"; }

log "=== passive supervisor start (pid $$) ==="

finalize_checkpoint() {
  actual=$(sha256sum "$CKPT/last.ckpt" | cut -d' ' -f1)
  log "sha256=$actual expect=$SHA"
  if [ "$actual" = "$SHA" ]; then
    log "SHA OK -> running finalize_repro.sh"
    bash "$ROOT/scripts/finalize_repro.sh" >> "$ROOT/checkpoints/passive_finalize.log" 2>&1
    rc=$?
    log "finalize exit=$rc"
    return $rc
  fi
  log "SHA MISMATCH - keeping file for inspection"
  return 1
}

for round in $(seq 1 96); do
  # 已完成则直接跳出
  if [ -f "$CKPT/last.ckpt" ] && [ "$(stat -c%s "$CKPT/last.ckpt" 2>/dev/null)" = "$TOTAL" ]; then
    log "checkpoint already complete"; finalize_checkpoint; break
  fi

  # 用 64KB 真实区间探测：8 字节探测会被 CDN 缓存命中误导为“已放行”
  off=$(( 4000000000 + (RANDOM % 2000) * 65536 ))
  code=$(curl -s -m 25 -H "Range: bytes=$off-$((off+65535))" \
    "https://drive.usercontent.google.com/download?id=$FID&export=download&confirm=t" \
    -o /tmp/probe.bin -w "%{http_code}")
  size=$(stat -c%s /tmp/probe.bin 2>/dev/null || echo 0)
  head9=$(head -c 9 /tmp/probe.bin 2>/dev/null || true)
  log "round $round probe http=$code bytes=$size at $off"

  if [ "$code" = "206" ] && [ "$size" = "65536" ] && [ "$head9" != "<!DOCTYPE" ]; then
    log "quota open -> start rate-limited download"
    cd "$ROOT/checkpoints" || exit 1
    GD_RATE_MBPS=0.45 GD_THREADS=4 GD_PIECE_KB=256 \
      "$PY3" "$ROOT/scripts/gdrive_ratelimited_download.py" "$FID" \
      "scenario_dreamer_ldm_large_waymo/last.ckpt" >> "$ROOT/checkpoints/passive_dl.log" 2>&1
    rc=$?
    log "downloader exited rc=$rc"
    if [ $rc -eq 0 ] && [ -f "$CKPT/last.ckpt" ]; then
      log "download finished, verifying sha256"
      finalize_checkpoint
      break
    fi
  else
    log "still throttled, sleeping 30min"
  fi
  sleep 1800
done
log "=== passive supervisor exit ==="
