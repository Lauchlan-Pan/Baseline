# HumanEval Evaluation

## Download Dataset from [openai/human-eval on GitHub](https://github.com/openai/human-eval) or [HF Datasets](https://huggingface.co/datasets/openai_humaneval).

Convert to `.jsonl.gz` format:
```bash
gzip HumanEval.jsonl
```

## Generate Code & Evaluate

The script generates code and evaluates it in one step:

```bash
python eval_humaneval_fast.py \
    --model_path <model> \
    --data_path <humaneval.jsonl.gz> \
    --output_dir <dir>
```

This script:
1. Generates code completions for all tasks
2. Automatically runs execution tests
3. Reports pass@1 rate

## Fix Indentation (if needed)

If you already have predictions and need to fix indentation issues:

```bash
python eval_humaneval_post_fix_indentation.py \
    --input_file <predictions.jsonl> \
    --output_file <fixed_predictions.jsonl>
```
