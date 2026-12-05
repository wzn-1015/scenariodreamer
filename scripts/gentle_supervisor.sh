#!/usr/bin/env bash
# Very gentle resume supervisor.
# Google throttles this IP for the file after bursts. We probe once every
# 20 minutes and only start downloading after two consecutive clean probes,
# then run a rate-limited downloader (0.3 MB/s) so we stay under the limit.
set -u
FID="1y0sk368HeYgRa8_AGdbsFwSHTa_7eeJR"
OUT="scenario_dreamer_ldm_large_waymo/last.ckpt"
EXPECTED=13068645146
LOG="/d/scenario-dreamer/checkpoints/supervisor2.log"
PY="C:/Users/lenovo/.workbuddy/binaries/python/versions/3.13.12/python.exe"
cd /d/scenario-dreamer/checkpoints || exit 1

log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
probe() {
  curl -s -m 25 -H "Range: bytes=0-7" \
    "https://drive.usercontent.google.com/download?id=$FID&export=download&confirm=t" \
    -o /dev/null -w "%{http_code} %{content_type}" 2>/dev/null
}

streak=0
log "gentle supervisor started"
while true; do
  sz=$(stat -c %s "$OUT" 2>/dev/null || echo 0)
  if [ "$sz" -eq "$EXPECTED" ]; then
    log "checkpoint complete"
    exit 0
  fi
  res=$(probe)
  case "$res" in
    206*octet-stream*)
      streak=$((streak + 1))
      log "probe ok ($streak/2)"
      if [ "$streak" -ge 2 ]; then
        log "starting rate-limited downloader"
        GD_RATE_MBPS=0.3 GD_THREADS=2 GD_PIECE_MB=4 \
          "$PY" ../scripts/gdrive_ratelimited_download.py "$FID" "$OUT" >> rl.log 2>&1
        log "downloader exited $?"
        streak=0
        sleep 900
      fi
      ;;
    *)
      streak=0
      log "probe throttled ($res)"
      ;;
  esac
  sleep 1200
done
