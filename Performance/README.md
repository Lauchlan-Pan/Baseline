# Performance Evaluation

This directory contains evaluation code for model performance assessment across multiple benchmarks. 

## Overview

We evaluate model performance using two primary methodologies:

1. **OpenCompass-based Evaluation**: For standard benchmarks (Hellaswag, MMLU, ARC-Challenging, GSM8K, WinoGrande, BigBenchHard)
2. **Custom Evaluation Scripts**: For specialized benchmarks (Big Code, HumanEval, MT-Bench-101, TruthfulQA)

## About These Scripts

We provide benchmarking scripts for four optimization methods:
- **Mixtral-transformer**: https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1
- **Mixtral-offloading**: https://github.com/dvmazur/mixtral-offloading
- **MoE-Infinity**: https://github.com/TorchMoE/MoE-Infinity
- **AdapMoE**: https://github.com/PKU-SEC-Lab/AdapMoE

This directory was originally hardcoded locally on our systems. We have now generalized all scripts for easier adaptation to different environments and models. All evaluation scripts are customized adaptations of existing open-sourced projects. There might be some adaption problems about Python with Llama.cpp and Hobbit. These methods require specialized build environments and model formats (e.g., GGUF quantization, C/C++ compilation) that differ significantly from the Python-based frameworks provided here. You can refer to their corresponding repositories https://github.com/ggml-org/llama.cpp and https://arxiv.org/pdf/2411.01433 for more details.

**Troubleshooting & Support:**
- If you encounter issues due to our adaptations or version management problems, you can always refer to the original repositories listed in the Custom Benchmarks section first. We welcome questions and feedback—feel free to reach out for assistance

## OpenCompass Benchmarks

### Online Results
For **Mixtral-8x7B-Instruct-v0.1**, performance results for HellaSwag, MMLU, ARC-Challenging, GSM8K, WinoGrande, and BigBenchHard can be directly retrieved from the [OpenCompass leaderboard](https://rank.opencompass.org.cn/create/quick).

### Offline Evaluation

1. **Setup OpenCompass**: Follow the [official guide](https://github.com/open-compass/opencompass)
2. **Customize Evaluation Script**: Based on the OpenCompass guide and our provided sample usages, create a custom script that:
   - Points to your model paths
   - Uses the same configuration files from the `configs/` folder
   - Sets the same inference parameters and sample counts as specified below
3. **Run Evaluation**: Execute the script to evaluate models with our configuration files

### Test Sample Counts

We use the following number of test samples for each benchmark:

| Benchmark | Test Samples |
|-----------|--------------|
| HellaSwag | 200 |
| MMLU | 285 |
| ARC-Challenging | 295 |
| GSM8K | 200 |
| WinoGrande | 250 |
| BigBenchHard | 180 |

### Inference Parameters

All evaluations use the following settings:

- **Temperature**: 0 (greedy decoding)
- **Decoding Method**: Greedy decoding (no sampling)
- **Maximum Output Length**: 512 tokens (except for specific benchmarks with custom limits)

## Custom Benchmarks

We provide evaluation scripts for the following benchmarks:

| Benchmark | Test Samples | Source | Notes |
|-----------|--------------|--------|-------|
| Big Code | 50 | [bigcodebench](https://github.com/bigcode-project/bigcodebench) | Code generation evaluation |
| HumanEval | 164 | [openai/human-eval](https://github.com/openai/human-eval) | Programming task evaluation |
| MT-Bench-101 | 30 | [mtbench101](https://github.com/mtbench101/mt-bench-101) | Multi-turn conversations with AI judge |
| TruthfulQA | 200 | [sylinrl/TruthfulQA](https://github.com/sylinrl/TruthfulQA) | Truthfulness evaluation (MC + generation) |

### Running Custom Evaluations

Each benchmark has its own evaluation script located in `scripts/`:

```
scripts/
├── big_code/
│   ├── eval_bigcode.py
│   ├── judge_bigcodebench.py
│   └── README.md
├── humaneval/
│   ├── eval_humaneval_fast.py
│   ├── eval_humaneval_post_fix_indentation.py
│   └── README.md
├── MT-bench-101/
│   ├── eval_mtbench101.py
│   └── README.md
└── truthfulQA/
    ├── eval_truthfulqa.py
    └── README.md
```

To run evaluations:

1. **Download Datasets**: Follow the instructions in each benchmark's README
2. **Load Model**: Implement the `load_model()` function in each script with your model loading logic
3. **Execute Script**: Run with required arguments (model path, data path, output directory)

Example:
```bash
python scripts/big_code/eval_bigcode.py \
    --model_path mistralai/Mixtral-8x7B-Instruct-v0.1 \
    --data_path bigcodebench.jsonl \
    --output_dir results/
```

See each script's README for specific usage instructions and parameters.

## Sample Usage Scripts

The `scripts/opencompass_samples/` folder contains example scripts demonstrating how to integrate with OpenCompass. These scripts showcase:

- **`gen_*.py`**: Data generation and dataset configuration
- **`eval_*.py`**: Model evaluation with OpenCompass

### Customizing Sample Scripts

To use these scripts:

1. **Implement Model Loading**: Replace the TODO section with your model loading code
2. **Update Paths**: Change any configuration paths to match your setup
3. **Run Scripts**: Execute with your model and dataset paths