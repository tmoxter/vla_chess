#!/usr/bin/env bash
set -euo pipefail

# Pod-side funnel datagen: runs generate_dataset --funnel over SHARDS processes, serializes the
# captures in SERIALIZE_SHARDS contiguous chunks in parallel, and merges the chunks into one LeRobot
# dataset at OUT. Video encoding is the slow part of serializing, and merging concatenates the
# chunks without re-encoding. Every step skips what is already done, so a rerun resumes. Prints
# EXIT_<code> at the end for polling.
#
#   FUNNEL_ARGS="--moves d7:d6,e7:e6 --plan-seed 86,5 --seeds 150 ..." START_FLAG=False \
#   OUT=/workspace/data/chess_pawns_x REPO_ID=vla_chess/x bash runpod/funnel_datagen.sh
#
# MERGE_FIRST lists datasets, space-separated, that the merge puts ahead of the new chunks, so a run
# with --first-slot extends a dataset holding the earlier slots.

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/root/eval-venv/bin/python}"
FUNNEL_ARGS="${FUNNEL_ARGS:?set FUNNEL_ARGS to the generate_dataset arguments after --funnel}"
OUT="${OUT:?set OUT to the dataset directory}"
REPO_ID="${REPO_ID:?set REPO_ID to the dataset repo id}"
# Whether the serialized state carries the move-start flag: True or False, matching --start-flag.
START_FLAG="${START_FLAG:?set START_FLAG to True or False}"
[[ "${START_FLAG}" == "True" || "${START_FLAG}" == "False" ]] || {
  echo "FATAL: START_FLAG must be True or False, got ${START_FLAG}" >&2
  exit 1
}
# Whether the serialized action carries the done label: True or False, matching --done-label.
DONE_LABEL="${DONE_LABEL:-False}"
[[ "${DONE_LABEL}" == "True" || "${DONE_LABEL}" == "False" ]] || {
  echo "FATAL: DONE_LABEL must be True or False, got ${DONE_LABEL}" >&2
  exit 1
}
SHARDS="${SHARDS:-$(nproc)}"
SERIALIZE_SHARDS="${SERIALIZE_SHARDS:-6}"
# Raw captures and the serialized chunks are only needed until the merge, so they default to the
# container disk; only the merged dataset is written to OUT, which may be a size-capped volume.
CAPTURES="${CAPTURES:-/root/captures}"
PARTS_DIR="${PARTS_DIR:-/root/parts}"
LOGDIR="${LOGDIR:-${OUT}-logs}"
read -r -a merge_first <<<"${MERGE_FIRST:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-${MUJOCO_GL}}"

cd "${REPO_DIR}"
mkdir -p "${LOGDIR}" "${CAPTURES}" "${PARTS_DIR}"
read -r -a funnel_args <<<"${FUNNEL_ARGS}"
echo "python=${PYTHON} MUJOCO_GL=${MUJOCO_GL} shards=${SHARDS} out=${OUT}"

pids=()
for ((i = 0; i < SHARDS; i++)); do
  "${PYTHON}" -m vla_chess.cli.generate_dataset --funnel "${funnel_args[@]}" \
    --out "${OUT}" --captures "${CAPTURES}" --shard "${i}/${SHARDS}" --no-serialize \
    >"${LOGDIR}/shard${i}.log" 2>&1 &
  pids+=($!)
done
fail=0
for pid in "${pids[@]}"; do wait "${pid}" || fail=1; done
kept=$(find "${CAPTURES}" -maxdepth 1 -name 'ep-*' -type d | wc -l)
echo "generation done (fail=${fail}); captures: ${kept}"
[[ "${fail}" == 0 ]] || { echo "EXIT_1"; exit 1; }
cp "${CAPTURES}"/*.json "${LOGDIR}/" 2>/dev/null || true

# Contiguous chunks of the sorted captures, each a directory of links, keep index order on merge.
mapfile -t episodes < <(find "${CAPTURES}" -maxdepth 1 -name 'ep-*' -type d | sort)
chunk=$(( (${#episodes[@]} + SERIALIZE_SHARDS - 1) / SERIALIZE_SHARDS ))
parts=()
pids=()
for ((i = 0; i < SERIALIZE_SHARDS; i++)); do
  slice=("${episodes[@]:i*chunk:chunk}")
  [[ ${#slice[@]} -gt 0 ]] || continue
  links="${CAPTURES}-part${i}"
  part="${PARTS_DIR}/$(basename "${OUT}")-part${i}"
  parts+=("${part}")
  if [[ -f "${part}/meta/info.json" ]]; then
    continue
  fi
  rm -rf "${links}" && mkdir -p "${links}"
  for ep in "${slice[@]}"; do ln -s "${ep}" "${links}/$(basename "${ep}")"; done
  "${PYTHON}" -c "from pathlib import Path; from vla_chess.cli.generate_dataset import serialize; \
print(serialize(Path('${links}'), Path('${part}'), '${REPO_ID}', start_flag=${START_FLAG}, done_label=${DONE_LABEL}))" \
    >"${LOGDIR}/serialize-part${i}.log" 2>&1 &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "${pid}" || fail=1; done
echo "serialization done (fail=${fail})"
[[ "${fail}" == 0 ]] || { echo "EXIT_1"; exit 1; }

# The merge writes to a sibling and is renamed into place, so a reader waiting for OUT never sees a
# partial dataset.
rm -rf "${OUT}.merging"
"${PYTHON}" -m vla_chess.cli.merge_datasets --out "${OUT}.merging" --repo-id "${REPO_ID}" \
  "${merge_first[@]}" "${parts[@]}" \
  2>&1 | tail -n 1
mv "${OUT}.merging" "${OUT}"
rm -rf "${parts[@]}"
echo "EXIT_0"
