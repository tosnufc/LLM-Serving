# LLM Serving: vLLM vs. TensorRT-LLM (vs. NIM, next)

Compare LLM serving engines on the same GPU, model and workload.
Only the server changes; the client and workload stay fixed.

## Setup
- GPU: RTX 3080 Laptop, 16 GB (Ampere, sm_86, BF16/INT8 Tensor Cores, no FP8/FP4). Host driver 595.99.02 (CUDA 13.2).
- Model: `Qwen/Qwen3-4B`, BF16 (~7.6 GB of weights). Downloaded once to `~/.cache/huggingface` and mounted into every container.
- Per-request context cap: 8192 tokens on both engines.
- Workload: random prompts, 512 tokens in, 256 out, `--ignore-eos` (fixed output length), concurrency 1 / 8 / 32.
- Client: `vllm bench serve` (vLLM 0.33.0 image) through `scripts/bench.sh`. It only speaks the OpenAI API, so it works against any engine.

Note: TensorRT-LLM 1.3.0 officially lists only the A100 for Ampere. sm_86 is not on the list, but it ran.

## Download the model
```
docker run --rm -u $(id -u):$(id -g) -e HF_HOME=/hf -v ~/.cache/huggingface:/hf --entrypoint python3 vllm/vllm-openai:latest -c "from huggingface_hub import snapshot_download; print(snapshot_download(\"Qwen/Qwen3-4B\"))"
```

## Servers (one at a time, both on port 8000)
vLLM 0.33.0:
```
docker run --name vllm --gpus all --ipc=host -p 8000:8000 -v ~/.cache/huggingface:/root/.cache/huggingface -e HF_HUB_OFFLINE=1 vllm/vllm-openai:latest --model Qwen/Qwen3-4B --max-model-len 8192
```

TensorRT-LLM 1.3.0:
```
docker run --name trtllm --gpus all --ipc=host -p 8000:8000 -v ~/.cache/huggingface:/root/.cache/huggingface -e HF_HUB_OFFLINE=1 -e TRTLLM_NO_USAGE_STATS=1 nvcr.io/nvidia/tensorrt-llm/release:1.3.0 trtllm-serve serve Qwen/Qwen3-4B --host 0.0.0.0 --port 8000 --max_seq_len 8192 --kv_cache_free_gpu_memory_fraction 0.7
```
- With the default KV fraction (0.9 of the memory free after weights), startup ran out of memory during warm-up. 0.7 fixed it.
- `--host 0.0.0.0` is needed so the published port can reach the server inside the container.

## Benchmark
```
scripts/bench.sh <concurrency> <num_prompts> <result_file>
scripts/bench.sh 1 20 results/vllm-0.33.0/c1.txt
scripts/bench.sh 8 40 results/vllm-0.33.0/c8.txt
scripts/bench.sh 32 128 results/vllm-0.33.0/c32.txt
```
Check `Total generated tokens` (5120 / 10240 / 32768). If it is lower, the server ignored `--ignore-eos` and the run is not comparable.

## Memory (16 GB GPU)
| | vLLM 0.33.0 | TensorRT-LLM 1.3.0 |
|---|---|---|
| Weights + runtime | 7.73 GiB | ~7.6 GiB |
| KV cache | 5.46 GiB, ~39.7k tokens | 4.54 GiB, 33,057 tokens |
| Startup | ~1-2 min | ~105 s (75 s profiling / autotuning) |
| Chunked prefill | on | off |

KV per token (Qwen3-4B): 2 x 36 layers x 8 KV heads x 128 x 2 bytes = 144 KiB.

## Results
| Concurrency | Metric | vLLM 0.33.0 | TRT-LLM 1.3.0 |
|---|---|---|---|
| 1 | Output tok/s | 42.96 | 42.25 |
| 1 | TPOT median (ms) | 22.88 | 23.31 |
| 1 | TTFT median (ms) | 135.8 | 136.4 |
| 8 | Output tok/s | 270.6 | 293.8 |
| 8 | TPOT median (ms) | 26.6 | 25.2 |
| 8 | TTFT median / p99 (ms) | 756 / 978 | 542 / 1,002 |
| 32 | Output tok/s | 697.7 | 711.3 |
| 32 | TPOT median (ms) | 43.1 | 38.2 |
| 32 | TTFT median / p99 (ms) | 1,362 / 2,831 | 1,906 / 3,678 |
| 32 | ITL p99 (ms) | 468.8 | 37.1 |

Full outputs are in `results/`. Single runs on a laptop GPU, so differences of a few percent are noise.

## Takeaways
1. **c=1: the engine does not matter.** Each token reads all ~8 GB of weights. 8 GB / ~448 GB/s = ~18 ms minimum; we measured ~23 ms (~80% of the bandwidth limit). Single-user speed = memory bandwidth / model size.
2. **Batching buys throughput with latency.** vLLM: c=1 to c=8 gave 6.3x more tok/s for +18% TPOT but 5x TTFT. c=32 gave diminishing returns (2.6x for 4x the users).
3. **Small throughput differences** (0-9%) on Ampere without FP8. NVIDIA's big published gains need Hopper/Blackwell features.
4. **The real difference is the latency shape under load (c=32).** vLLM admits new requests fast (lower TTFT) but running streams stutter (ITL p99 469 ms). TensorRT-LLM keeps running streams smooth (ITL p99 37 ms) but new users wait longer (TTFT +40%). This is a hypothesis from the numbers, not checked in the code.
5. **Capacity is set by the SLO, not memory.** KV fits ~50 requests; "TTFT p99 < 1 s" allows only ~8.
6. **Operations:** vLLM started first time and supports compute capability 7.5+. TensorRT-LLM needed a memory fix, starts slower, needs a GPU even for `--help`, has telemetry on by default, and does not officially support sm_86. Since 1.3.0 it has no TensorRT engine build any more (PyTorch backend only).

## Not checked yet
- Whether `TRTLLM_NO_USAGE_STATS=1` really disabled telemetry (the config dump still showed `disabled=False`).
- TensorRT-LLM `max_input_len=1024` in the config dump: what happens with longer prompts.
