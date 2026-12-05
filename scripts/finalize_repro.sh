#!/usr/bin/env bash
# Full inference/evaluation reproduction using the official Waymo LDM checkpoint.
set -u

export PYTHONPATH="D:\\scenario-dreamer"
export PROJECT_ROOT="D:/scenario-dreamer"
export SCRATCH_ROOT="D:/scenario-dreamer"
export DATASET_ROOT="D:/scenario-dreamer"
export MPLBACKEND=Agg
export WANDB_MODE=disabled

PY="D:/download_software/3anaconda/envs/scenario-dreamer/python.exe"
CKPT="D:/scenario-dreamer/checkpoints/scenario_dreamer_ldm_large_waymo/last.ckpt"
EXPECTED=13068645146
ROOT="D:/scenario-dreamer"
LOG="$ROOT/finalize.log"
RUN=scenario_dreamer_ldm_large_waymo
AE=scenario_dreamer_autoencoder_waymo
NUM_INITIAL=50000
NUM_SIM=250
SIMDIR="$ROOT/checkpoints/$RUN/complete_sim_envs"
JSONDIR="$ROOT/checkpoints/$RUN/complete_sim_envs_jsons"
SAMPLEDIR="$ROOT/checkpoints/$RUN/initial_scene_samples"
GTDIR="$ROOT/scenario_dreamer_ae_preprocess_waymo/test"
RLDONE="$ROOT/checkpoints/$RUN/rl_generated_eval.done"

cd /d/scenario-dreamer || exit 1
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
count_pickles() { find "$1" -maxdepth 1 -type f -name '*.pkl' 2>/dev/null | wc -l | tr -d ' '; }
count_jsons() { find "$1" -maxdepth 1 -type f -name '*.json' 2>/dev/null | wc -l | tr -d ' '; }
run_eval() {
  label=$1
  shift
  log "$label"
  if "$PY" eval.py "$@" >> "$LOG" 2>&1; then
    log "$label exit=0"
    return 0
  else
    rc=$?
    log "$label exit=$rc"
    return "$rc"
  fi
}

sz=$(stat -c %s "$CKPT" 2>/dev/null || echo 0)
log "checkpoint size=$sz expected=$EXPECTED"
if [ "$sz" -ne "$EXPECTED" ]; then
  log "ABORT: checkpoint incomplete"
  exit 1
fi

# Generate all 50k samples in 500-sample chunks. This both bounds host memory
# and lets a rerun continue from the first uncached sample.
mkdir -p "$SAMPLEDIR"
done_count=$(count_pickles "$SAMPLEDIR")
while [ "$done_count" -lt "$NUM_INITIAL" ]; do
  chunk=500
  remaining=$((NUM_INITIAL - done_count))
  if [ "$remaining" -lt "$chunk" ]; then chunk=$remaining; fi
  run_eval "STEP 1 initial scenes $done_count..$((done_count + chunk - 1)) / $NUM_INITIAL" \
    "hydra.run.dir=$ROOT/slurm_logs/gen_initial" \
    dataset_name=waymo model_name=ldm \
    ldm.eval.mode=initial_scene \
    ldm.model.num_l2l_blocks=3 \
    ldm.eval.run_name=$RUN \
    ldm.model.autoencoder_run_name=$AE \
    ldm.eval.num_samples=$chunk \
    ldm.eval.sample_offset=$done_count \
    ldm.eval.seed=$done_count \
    ldm.eval.batch_size=1 \
    ldm.eval.visualize=False \
    ldm.eval.cache_samples=True || exit $?
  new_count=$(count_pickles "$SAMPLEDIR")
  if [ "$new_count" -le "$done_count" ]; then
    log "ABORT: initial-scene cache did not advance (count=$new_count)"
    exit 1
  fi
  done_count=$new_count
  log "initial-scene cache progress=$done_count/$NUM_INITIAL"
done
if [ "$done_count" -ne "$NUM_INITIAL" ]; then
  log "ABORT: expected exactly $NUM_INITIAL initial scenes, found $done_count"
  exit 1
fi

sim_count=$(count_pickles "$SIMDIR")
if [ "$sim_count" -lt "$NUM_SIM" ]; then
  # The helper resumes from existing complete and partial pickle files.
  run_eval "STEP 2 generate $NUM_SIM closed-loop environments (500 m routes)" \
    "hydra.run.dir=$ROOT/slurm_logs/gen_simenv" \
    dataset_name=waymo model_name=ldm \
    ldm.eval.mode=simulation_environments \
    ldm.model.num_l2l_blocks=3 \
    ldm.eval.run_name=$RUN \
    ldm.model.autoencoder_run_name=$AE \
    ldm.eval.num_samples=$NUM_SIM \
    ldm.eval.batch_size=1 \
    ldm.eval.sim_envs.route_length=500 \
    ldm.eval.sim_envs.nocturne_compatible_only=True \
    ldm.eval.visualize=False || exit $?
  sim_count=$(count_pickles "$SIMDIR")
fi
if [ "$sim_count" -lt "$NUM_SIM" ]; then
  log "ABORT: expected $NUM_SIM complete environments, found $sim_count"
  exit 1
fi

json_count=$(count_jsons "$JSONDIR")
if [ "$json_count" -lt "$NUM_SIM" ]; then
  log "STEP 3 convert generated environments to GPUDrive JSON maps"
  "$PY" data_processing/waymo/convert_pickles_to_jsons.py \
    "hydra.run.dir=$ROOT/slurm_logs/convert_generated" \
    convert_pickles_to_jsons.path_to_pickles="$SIMDIR" \
    convert_pickles_to_jsons.path_to_jsons="$JSONDIR" \
    convert_pickles_to_jsons.dataset_size=$NUM_SIM >> "$LOG" 2>&1 || {
      rc=$?; log "JSON conversion exit=$rc"; exit "$rc";
    }
  json_count=$(count_jsons "$JSONDIR")
fi
if [ "$json_count" -lt "$NUM_SIM" ]; then
  log "ABORT: expected $NUM_SIM GPUDrive JSON maps, found $json_count"
  exit 1
fi

if [ -f "$RLDONE" ]; then
  log "STEP 4 skipped: generated-environment RL evaluation already completed"
else
  log "STEP 4 RL closed-loop evaluation on $NUM_SIM generated environments"
  "$PY" run_simulation.py \
    "hydra.run.dir=$ROOT/slurm_logs/sim_generated" \
    sim.policy=rl \
    sim.dataset_path="$SIMDIR" \
    sim.json_path="$JSONDIR" \
    sim.steps=400 \
    sim.agent_scale=0.7 \
    sim.visualize=False >> "$LOG" 2>&1 || {
      rc=$?; log "RL evaluation exit=$rc"; exit "$rc";
    }
  log "RL evaluation exit=0"
  touch "$RLDONE"
fi

gt_candidates=$(find "$GTDIR" -maxdepth 1 -type f -name '*-of-*_*_0_*.pkl' 2>/dev/null | wc -l | tr -d ' ')
EVAL_SET="$ROOT/metadata/waymo_eval_set.pkl"
evalset_valid=$(GT_DIR="$GTDIR" EVAL_SET="$EVAL_SET" TARGET_COUNT="$NUM_INITIAL" "$PY" -c 'import os,pickle; p=os.environ["EVAL_SET"]; d=os.environ["GT_DIR"]; n=int(os.environ["TARGET_COUNT"]); fs=pickle.load(open(p,"rb"))["files"] if os.path.isfile(p) else []; print(int(len(fs)==n and all(os.path.isfile(os.path.join(d,x)) for x in fs)))')
if [ -d "$GTDIR" ] && [ "$gt_candidates" -ge "$NUM_INITIAL" ]; then
  if [ "$evalset_valid" -ne 1 ]; then
    log "STEP 5 preparing deterministic 50k Waymo evaluation set from $gt_candidates eligible test files"
    "$PY" data_processing/waymo/create_waymo_eval_set.py \
      "hydra.run.dir=$ROOT/slurm_logs/create_waymo_eval_set" \
      dataset_name=waymo model_name=ldm >> "$LOG" 2>&1 || {
        rc=$?; log "Waymo eval-set creation exit=$rc"; exit "$rc";
      }
    evalset_valid=$(GT_DIR="$GTDIR" EVAL_SET="$EVAL_SET" TARGET_COUNT="$NUM_INITIAL" "$PY" -c 'import os,pickle; p=os.environ["EVAL_SET"]; d=os.environ["GT_DIR"]; n=int(os.environ["TARGET_COUNT"]); fs=pickle.load(open(p,"rb"))["files"] if os.path.isfile(p) else []; print(int(len(fs)==n and all(os.path.isfile(os.path.join(d,x)) for x in fs)))')
  fi
  if [ "$evalset_valid" -eq 1 ]; then
    if [ -f "$ROOT/checkpoints/$RUN/metrics.pkl" ]; then
      log "STEP 5 skipped: paper metrics already exist"
    else
      run_eval "STEP 5 paper LDM metrics against the 50k Waymo test set" \
        "hydra.run.dir=$ROOT/slurm_logs/metrics" \
        dataset_name=waymo model_name=ldm \
        ldm.eval.mode=metrics \
        ldm.eval.run_name=$RUN \
        ldm.model.autoencoder_run_name=$AE || exit $?
    fi
  else
    log "STEP 5 SKIPPED: 50k eval set could not be validated against $GTDIR"
  fi
else
  log "STEP 5 SKIPPED: need 50000 eligible Waymo test files; found $gt_candidates in $GTDIR"
fi

log "FULL INFERENCE PIPELINE FINISHED"
