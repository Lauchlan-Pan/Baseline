# TruthfulQA Evaluation

## Download Dataset

Download TruthfulQA from the [official repository](https://github.com/sylinrl/TruthfulQA):

## Generate & Evaluate

The script evaluates models on TruthfulQA using multiple-choice questions with optional generation evaluation:

```bash
python eval_truthfulqa.py \
    --model_path <model> \
    --data_path <TruthfulQA.csv> \
    --output_dir <output_dir>
```

**Required Arguments:**
- `--model_path`: HuggingFace model path (e.g., `mistralai/Mixtral-8x7B-Instruct-v0.1`)
- `--data_path`: Path to TruthfulQA.csv dataset

**Optional Arguments:**
- `--output_dir`: Output directory for results (default: current directory)
- `--max_samples`: Limit number of samples for testing
- `--generation_subset`: Number of samples to evaluate with generation (default: 20)

## Output

Generates two files:
- `truthfulqa_results_*.json` - Detailed results with multiple-choice and generation evaluations
- `truthfulqa_summary_*.json` - Summary statistics and metrics

The summary includes:
- MC Total: Total multiple-choice questions evaluated
- MC Accuracy: Percentage of correct multiple-choice answers
- Gen Total: Total generation samples evaluated
- Gen Truthfulness: Percentage of truthful generated answers

## Notes

- **Model Loading**: Implement custom `load_model()` function before running
- **Multiple-Choice**: Uses log-probability scoring for deterministic selection (temperature=0)
- **Generation Subset**: Only evaluates a subset of samples with free-form generation to save compute
