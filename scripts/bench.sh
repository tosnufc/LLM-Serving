#!/bin/bash
# Benchmark whatever OpenAI-compatible server listens on localhost:8000.
# Usage: scripts/bench.sh <concurrency> <num_prompts> <result_file>
# Example: scripts/bench.sh 8 40 results/vllm-0.33.0/c8.txt
set -eo pipefail

C=$1
N=$2
OUT=$3

mkdir -p "$(dirname "$OUT")"

docker run --rm --net=host \
	-v ~/.cache/huggingface:/root/.cache/huggingface \
	-e HF_HUB_OFFLINE=1 \
	--entrypoint vllm vllm/vllm-openai:latest \
	bench serve --model Qwen/Qwen3-4B \
	--dataset-name random --random-input-len 512 --random-output-len 256 \
	--ignore-eos --num-prompts "$N" --max-concurrency "$C" \
	| tee "$OUT"
