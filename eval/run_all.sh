#!/usr/bin/env bash
# Run the whole benchmark: threshold choice on val, break detection, RAG, CPU speed,
# then the report.
#   bash eval/run_all.sh MODEL_DIR [DATA_DIR] [SETS_DIR] [OUT_DIR]
set -euo pipefail

MODEL=$1
DATA=${2:-outputs/full/chunkpoint-data}
SETS=${3:-outputs/eval-sets}
OUT=${4:-outputs}
WINDOW=${WINDOW:-1024}
STRIDE=${STRIDE:-512}
COMMON=(--model "$MODEL" --window "$WINDOW" --stride "$STRIDE")

# thresholds of chunkpoint, SaT and fine-chunker are chosen on the validation split
read -r -a TUNED < <(python -m eval.tune "${COMMON[@]}" --data "$DATA" --out "$OUT/tune_val.jsonl")
[ "${#TUNED[@]}" -eq 3 ] || { echo "threshold choice failed" >&2; exit 1; }
METHODS=("${TUNED[@]}" chonky semantic recursive-1000 fixed-256)
echo "methods: ${METHODS[*]}"

python -m eval.benchmark "${COMMON[@]}" --methods "${METHODS[@]}" \
    --data "$DATA" --sets-dir "$SETS" --out "$OUT/benchmark.jsonl"
python -m eval.rag "${COMMON[@]}" --methods gold "${METHODS[@]}" \
    --data "$DATA" --out "$OUT/rag.jsonl"
CUDA_VISIBLE_DEVICES="" python -m eval.benchmark "${COMMON[@]}" --methods "${METHODS[@]}" \
    --data "$DATA" --sets test --per-lang 10 --out "$OUT/benchmark_cpu.jsonl"
python -m eval.report --bench "$OUT/benchmark.jsonl" --rag "$OUT/rag.jsonl" \
    --cpu "$OUT/benchmark_cpu.jsonl"
