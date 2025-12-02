# Speed Benchmarking Scripts

This directory contains inference speed benchmarking scripts for evaluating different MoE (Mixture of Experts) optimization approaches.

## Overview

These scripts measure key inference performance metrics:
- **TTFT (Time To First Token)**: Prefill latency in milliseconds
- **Decode Speed**: Token generation throughput in tokens/second
- **Throughput**: End-to-end token processing rate in tokens/second

## About These Scripts

This directory was originally hardcoded locally on our systems. We have now generalized all scripts for easier adaptation to different environments and models. There might be some adaption or version management problems. If you encounter any issues, feel free to reach out for assistance.

## Supported Approaches

We provide benchmarking scripts for four optimization methods:
- **Mixtral-transformer**: https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1
- **Mixtral-offloading**: https://github.com/dvmazur/mixtral-offloading
- **MoE-Infinity**: https://github.com/TorchMoE/MoE-Infinity
- **AdapMoE**: https://github.com/PKU-SEC-Lab/AdapMoE

For additional approaches (Llama.cpp, Hobbit), please refer to their respective repositories. These methods require specialized build environments and model formats (e.g., GGUF quantization, C/C++ compilation) that differ significantly from the Python-based frameworks provided here, making them better suited for evaluation using their native toolchains:
- Llama.cpp: https://github.com/ggml-org/llama.cpp
- Hobbit: https://arxiv.org/pdf/2411.01433

## Datasets

Test prompts are provided in `datasets/` (sourced from [Alpaca Dataset](https://github.com/gururise/AlpacaDataCleaned)):
- `speed_test_sentences_16.txt`: 30 prompts, ~16 input tokens each
- `speed_test_sentences_128.txt`: 30 prompts, ~128 input tokens each

## Usage

### Basic Command Structure

All scripts follow a consistent interface:

```bash
python <script_name> \
  --model /path/to/model \
  --input-file /path/to/prompts.txt \
  --output-file /path/to/outputs.txt \
  --n-token <generation_length>
```

### Arguments

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| `--model` | Yes | - | Path to model directory or HuggingFace model ID |
| `--input-file` | Yes | - | Path to input prompts file (one per line) |
| `--output-file` | No | - | Path to save generated sequences |
| `--n-token` | No | 64 | Number of tokens to generate per prompt |

### Running Complete Benchmarks

To comprehensively evaluate performance across different input/output configurations, run all four combinations.

