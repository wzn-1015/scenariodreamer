#!/usr/bin/env bash
# Cool-down supervisor: Google throttles this IP for the file after heavy use.
# Probe lightly every 20 minutes; when the throttle lifts, resume with LOW
# concurrency so we do not immediately re-trigger it.
set -u
FID="1y0sk368HeYgRa8_AGdbsFwSHTa_7eeJR"
OUT="scenario_dreamer_ldm_large_waymo/last.ckpt"
EXPECTED=13068645146
LOG="/d/scenario-dreamer/checkpoints/supervisor.log"
PY="C:/Users/lenovo/.workbuddy/binaries/python/versions/3.13.12/python.exe"
cd /d/scenario-dreamer/checkpoints || exit 1

log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }

log "supervisor (cool-down mode) started"
while true; do
  sz=$(stat -c %s "$OUT" 2>/dev/null || echo 0)
  if [ "$sz" -eq "$EXPECTED" ]; then
    log "checkpoint complete"
    exit 0
  fi
  res=$(curl -s -m 25 -H "Range: bytes=0-7" \
        "https://drive.usercontent.google.com/download?id=$FID&export=download&confirm=t" \
        -o /dev/null -w "%{http_code} %{content_type}" 2>/dev/null)
  case "$res" in
    206*octet-stream*)
      log "throttle lifted ($res) -> downloading with 4 threads"
      "$PY" ../scripts/gdrive_robust_download.py "$FID" "$OUT" 4 >> robust.log 2>&1
      log "downloader exited $?"
      sleep 600
      ;;
    *)
      log "still throttled ($res)"
      sleep 1200
      ;;
  esac
done
