#!/usr/bin/env bash
# =============================================================================
# UniMX-TC GPU Bit-Exact Verification & End-to-End LLM/BERT Evaluation Runner
# Requires: Python 3.10+, PyTorch 2.x (CUDA), Triton, transformers, datasets
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${REPO_ROOT}/gpu_eval/src"
export PHASE4_OUT="${PHASE4_OUT:-${REPO_ROOT}/gpu_eval/out}"
export TOKENIZERS_PARALLELISM="false"
export SKIP_DONE="${SKIP_DONE:-1}"
PYBIN="${PYBIN:-python3}"

mkdir -p "${PHASE4_OUT}/logs"

echo "=== [Stage 0] Bit-Exact GPU Triton vs. unimx_golden.py (All 14 Modes) ==="
${PYBIN} "${SRC}/01_verify_bitexact_gpu.py" 2>&1 | tee "${PHASE4_OUT}/logs/gate0.log"

echo "=== [Stage 1] Exp 4A-1 (TensorGauge VRR/Drift) & Exp 4B-1/2 (OBSR vs. DGDN) ==="
${PYBIN} "${SRC}/exp4a_tensorgauge_and_bert.py" --part tensorgauge --gpu 0 --out-dir "${PHASE4_OUT}"
${PYBIN} "${SRC}/exp4b_obsr_vs_dgdn.py" --gpu 0 --skip-real-llm --out-dir "${PHASE4_OUT}"

echo "=== [Stage 2] Exp 4A-2 (BERT-base GLUE SST-2 & CoLA Fine-Tuning) ==="
${PYBIN} "${SRC}/exp4a_tensorgauge_and_bert.py" --part bert --gpu 0 --tasks sst2 cola --out-dir "${PHASE4_OUT}"

echo "=== [Stage 3] Exp 4B-3 (Real Qwen2.5-7B 9-Layer SQNR) & RTL Trace Export ==="
${PYBIN} "${SRC}/exp4b_obsr_vs_dgdn.py" --gpu 0 --model "Qwen/Qwen2.5-7B" --out-dir "${PHASE4_OUT}"
${PYBIN} "${SRC}/export_llm_traces.py" --gpu 0 --model "Qwen/Qwen2.5-7B" --out-dir "${PHASE4_OUT}"

echo "=== [Stage 4] Exp 4C (End-to-End Qwen2.5-7B & Llama-3-8B WikiText-2/C4/5-Task ZS) ==="
${PYBIN} "${SRC}/exp4c_llm_eval.py" --gpu 0 --model-tag qwen25_7b \
    --model-candidates "Qwen/Qwen2.5-7B" --out-dir "${PHASE4_OUT}"
${PYBIN} "${SRC}/exp4c_llm_eval.py" --gpu 0 --model-tag llama3_8b \
    --model-candidates "meta-llama/Meta-Llama-3-8B" "NousResearch/Meta-Llama-3-8B" --out-dir "${PHASE4_OUT}"

echo "=== [Stage 5] Parse Summary ==="
${PYBIN} "${SRC}/parse_phase4_results.py" --out-dir "${PHASE4_OUT}"
