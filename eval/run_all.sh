#!/usr/bin/env bash
# Run the whole benchmark: break detection, RAG, CPU speed, then the report.
#   bash eval/run_all.sh MODEL_DIR [DATA_DIR] [SETS_DIR] [OUT_DIR]
set -euo pipefail

MODEL=$1
DATA=${2:-outputs/full/cutpoint-data}
SETS=${3:-outputs/eval-sets}
OUT=${4:-outputs}
CUTPOINT=${CUTPOINT:-cutpoint@0.8}
WINDOW=${WINDOW:-1024}
STRIDE=${STRIDE:-512}

METHODS=("$CUTPOINT" chonky sat-12l@0.2 fine-chunker@0.5 semantic recursive-1000 fixed-256)
COMMON=(--model "$MODEL" --window "$WINDOW" --stride "$STRIDE")

python -m eval.benchmark "${COMMON[@]}" --methods "${METHODS[@]}" \
    --data "$DATA" --sets-dir "$SETS" --out "$OUT/benchmark.jsonl"
python -m eval.rag "${COMMON[@]}" --methods gold "${METHODS[@]}" \
    --data "$DATA" --out "$OUT/rag.jsonl"
CUDA_VISIBLE_DEVICES="" python -m eval.benchmark "${COMMON[@]}" --methods "${METHODS[@]}" \
    --data "$DATA" --sets test --per-lang 10 --out "$OUT/benchmark_cpu.jsonl"
python -m eval.report --bench "$OUT/benchmark.jsonl" --rag "$OUT/rag.jsonl" \
    --cpu "$OUT/benchmark_cpu.jsonl"
