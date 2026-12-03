#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${1:?用法: bash scripts/eval_model.sh <model_dir> <tag>}"
TAG="${2:?用法: bash scripts/eval_model.sh <model_dir> <tag>}"
SNAPSHOT="data/mock_arxiv_snapshot.json"

declare -A SPLITS=(
  ["v6_rl_train"]="data/splits/v6_grpo_train_local.json:rl_train"
  ["v381_dev"]="data/splits/v3_81.json:dev"
  ["v381_iid"]="data/splits/v3_81.json:iid_test"
  ["v381_ood"]="data/splits/v3_81.json:ood_test"
)

for NAME in v6_rl_train v381_dev v381_iid v381_ood; do
  OUT_DIR="artifacts/eval_${TAG}_${NAME}_r3_s45"
  echo "=========================================="
  echo "Evaluating ${TAG} on ${NAME} -> ${OUT_DIR}"
  echo "=========================================="
  python -u -m AgenticArxiv.benchmark.run_benchmark \
    --agents regex \
    --model "${MODEL_DIR}" \
    --backend transformers \
    --local-dtype bfloat16 \
    --offline \
    --snapshot "${SNAPSHOT}" \
    --task-set expanded \
    --split "${SPLITS[$NAME]}" \
    --repeat 3 \
    --seed 45 \
    --output "${OUT_DIR}" \
    --save-traces
done
