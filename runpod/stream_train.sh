#!/usr/bin/env bash
set -euo pipefail

# Pod-side streamed training. Builds the offline startup set (schema, normalization statistics and
# eval set) with funnel_datagen.sh unless it exists, starts GEN_SHARDS funnel generators that keep
# writing fresh episodes into the spool, trains with train.sh reading samples from the spool, and
# stops the generators once training ends. Knobs come from the environment (see stream_m66.env).
# Prints EXIT_<code> at the end for polling.
#
#   set -a; source /root/run.env; set +a; bash runpod/stream_train.sh

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export VENV="${VENV:-/root/eval-venv}"
PYTHON="${VENV}/bin/python"
FUNNEL_ARGS="${FUNNEL_ARGS:?set FUNNEL_ARGS to the generate_dataset arguments shared by both sets}"
OFFLINE_SEEDS="${OFFLINE_SEEDS:?set OFFLINE_SEEDS, slots per move in the offline startup set}"
OFFLINE_ROOT="${OFFLINE_ROOT:?set OFFLINE_ROOT, where the offline startup set is written}"
DATASET_REPO_ID="${DATASET_REPO_ID:?set DATASET_REPO_ID}"
SPOOL="${SPOOL:-/root/spool}"
# Captures each generator keeps; the spool holds about GEN_SHARDS * SPOOL_KEEP episodes.
SPOOL_KEEP="${SPOOL_KEEP:?set SPOOL_KEEP, captures kept per generator}"
# The spool draws from its own seed so it never repeats the offline set's episodes.
SPOOL_MASTER_SEED="${SPOOL_MASTER_SEED:-1000003}"
# Episodes in the spool before training starts, so the first batches are not all from a few.
SPOOL_MIN="${SPOOL_MIN:-200}"
GEN_SHARDS="${GEN_SHARDS:?set GEN_SHARDS, the number of generator processes}"
LOGDIR="${LOGDIR:?set LOGDIR, where generator logs go}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-${MUJOCO_GL}}"

cd "${REPO_DIR}"
mkdir -p "${LOGDIR}" "${SPOOL}"

if [[ ! -f "${OFFLINE_ROOT}/meta/info.json" ]]; then
  echo "building the offline startup set at ${OFFLINE_ROOT}"
  FUNNEL_ARGS="${FUNNEL_ARGS} --seeds ${OFFLINE_SEEDS}" OUT="${OFFLINE_ROOT}" \
    REPO_ID="${DATASET_REPO_ID}" START_FLAG=False DONE_LABEL=True PYTHON="${PYTHON}" \
    SHARDS="${GEN_SHARDS}" CAPTURES=/root/offline-captures LOGDIR="${LOGDIR}/offline" \
    bash runpod/funnel_datagen.sh | tail -n 3
  rm -rf /root/offline-captures
fi

read -r -a funnel_args <<<"${FUNNEL_ARGS}"
gen_pids=()
stop_generators() {
  for pid in "${gen_pids[@]}"; do kill "${pid}" 2>/dev/null || true; done
}
trap stop_generators EXIT
for ((i = 0; i < GEN_SHARDS; i++)); do
  "${PYTHON}" -m vla_chess.cli.generate_dataset --funnel "${funnel_args[@]}" \
    --seeds 1000000 --master-seed "${SPOOL_MASTER_SEED}" --spool-keep "${SPOOL_KEEP}" \
    --out "${SPOOL}-unused" --captures "${SPOOL}" --shard "${i}/${GEN_SHARDS}" \
    >"${LOGDIR}/gen${i}.log" 2>&1 &
  gen_pids+=($!)
done
echo "started ${GEN_SHARDS} generators: ${gen_pids[*]}"

until [[ $(find "${SPOOL}" -maxdepth 1 -name 'ep-*' -not -name '*.tmp' -type d | wc -l) -ge ${SPOOL_MIN} ]]; do
  for pid in "${gen_pids[@]}"; do
    kill -0 "${pid}" 2>/dev/null || { echo "a generator died; see ${LOGDIR}"; echo "EXIT_1"; exit 1; }
  done
  sleep 30
done
echo "spool holds ${SPOOL_MIN} episodes; training"

export DATASET_ROOT="${OFFLINE_ROOT}"
export EXTRA_TRAIN_ARGS="--stream-spool ${SPOOL} ${STREAM_ARGS:-} ${EXTRA_TRAIN_ARGS:-}"
status=0
bash runpod/train.sh || status=$?
stop_generators
echo "EXIT_${status}"
exit "${status}"
