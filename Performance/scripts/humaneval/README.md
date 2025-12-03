# HumanEval Evaluation

## Download Dataset from [openai/human-eval on GitHub](https://github.com/openai/human-eval) or [HF Datasets](https://huggingface.co/datasets/openai_humaneval).

Convert to `.jsonl.gz` format:
```bash
gzip HumanEval.jsonl
```

## Dependencies

```bash
pip install human-eval
```

## Generate Code & Evaluate

The script generates code and evaluates it in one step:

```bash
python eval_humaneval_fast.py \
    --model_path <model> \
    --data_path <humaneval.jsonl.gz> \
    --output_dir <dir>
```

**Optional Arguments:**
- `--max_samples`: Limit number of samples for quick testing (default: None = all 164 samples)

**Note:** Full evaluation requires all 164 samples. If using `--max_samples`, only code generation will be performed without execution testing.

This script:
1. Generates code completions for all tasks
2. Automatically runs execution tests (only if all 164 samples processed)
3. Reports pass@1 rate

## Model Configuration

The script includes a `load_model()` function with the following default settings: 

**TODO:** Customize the `load_model()` function in the script to import and initialize your model.

## Fix Indentation (if needed)

If you already have predictions and need to fix indentation issues:

```bash
python eval_humaneval_post_fix_indentation.py \
    --input_file <predictions.jsonl> \
    --output_file <fixed_predictions.jsonl>
```
