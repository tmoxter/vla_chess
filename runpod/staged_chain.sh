#!/usr/bin/env bash
set -euo pipefail

# Pod-side curriculum chain: waits for the first-stage training in tmux session "train" to end,
# evaluates its final checkpoint, trains the second stage from it and evaluates that. Each stage's
# knobs come from an env file in the repo; evaluation arguments come from STAGE1_EVAL_ARGS and
# STAGE2_EVAL_ARGS. Prints CHAIN_<step> markers for polling and CHAIN_EXIT_<code> at the end.
#
#   STAGE1_ENV=runpod/configs/m10_jit_warm.env STAGE2_ENV=runpod/configs/m10_nb400_staged.env \
#   STAGE1_EVAL_ARGS="--moves ... --rollouts 100" STAGE2_EVAL_ARGS="..." bash runpod/staged_chain.sh

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE1_ENV="${STAGE1_ENV:?set STAGE1_ENV}"
STAGE2_ENV="${STAGE2_ENV:?set STAGE2_ENV}"
STAGE1_EVAL_ARGS="${STAGE1_EVAL_ARGS:?set STAGE1_EVAL_ARGS}"
STAGE2_EVAL_ARGS="${STAGE2_EVAL_ARGS:?set STAGE2_EVAL_ARGS}"
VENV="${VENV:-/root/vla-venv}"
TRAIN_SCRIPT="${TRAIN_SCRIPT:-/root/train.sh}"
trap 'echo "CHAIN_EXIT_$?"' EXIT
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl

final_checkpoint() {
  local output_dir="$1" steps="$2"
  printf '%s/checkpoints/%06d/pretrained_model' "${output_dir}" "${steps}"
}

evaluate() {
  local checkpoint="$1" out_dir="$2" eval_args="$3"
  mkdir -p "${out_dir}"
  read -r -a args <<<"${eval_args}"
  (cd "${REPO_DIR}" && "${VENV}/bin/python" -m vla_chess.cli.eval_metrics \
    --local-checkpoint "${checkpoint}" "${args[@]}" --device cuda --no-reference \
    --record-states "${out_dir}/states" --out "${out_dir}/metrics.json" >"${out_dir}/eval.log" 2>&1)
  tail -n 2 "${out_dir}/eval.log"
}

while tmux has-session -t train 2>/dev/null; do sleep 60; done
(set -a; source "${REPO_DIR}/${STAGE1_ENV}"; set +a
 checkpoint="$(final_checkpoint "${OUTPUT_DIR}" "${STEPS}")"
 [[ -f "${checkpoint}/model.safetensors" ]] || { echo "CHAIN_STAGE1_MISSING ${checkpoint}"; exit 1; }
 echo "CHAIN_STAGE1_TRAINED $(date -u +%H:%M)"
 evaluate "${checkpoint}" "${OUTPUT_DIR}_eval" "${STAGE1_EVAL_ARGS}")
echo "CHAIN_STAGE1_EVALUATED $(date -u +%H:%M)"

(set -a; source "${REPO_DIR}/${STAGE2_ENV}"; set +a
 bash "${TRAIN_SCRIPT}" >/root/train2.log 2>&1
 checkpoint="$(final_checkpoint "${OUTPUT_DIR}" "${STEPS}")"
 [[ -f "${checkpoint}/model.safetensors" ]] || { echo "CHAIN_STAGE2_MISSING ${checkpoint}"; exit 1; }
 echo "CHAIN_STAGE2_TRAINED $(date -u +%H:%M)"
 evaluate "${checkpoint}" "${OUTPUT_DIR}_eval" "${STAGE2_EVAL_ARGS}")
echo "CHAIN_STAGE2_EVALUATED $(date -u +%H:%M)"
