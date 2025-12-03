# MT-Bench-101 Evaluation

## Download Dataset

Download MT-Bench-101 from [GitHub](https://github.com/mtbench101/mt-bench-101)

## Requirements

Requires OpenAI API access (or compatible API with same interface):

```bash
pip install openai httpx
```

## Generate & Evaluate

The script generates responses and evaluates them with a judge model in one shot:

```bash
python eval_mtbench101.py \
    --model_path <model> \
    --data_path <mtbench101.jsonl> \
    --api_key <your-api-key> \
    --api_base <api-url> \
    --output_dir <output_dir>
```

**Required Arguments:**
- `--model_path`: HuggingFace model path (e.g., `mistralai/Mixtral-8x7B-Instruct-v0.1`)
- `--data_path`: Path to MT-Bench-101.jsonl dataset
- `--api_key`: OpenAI API key (or compatible service)
- `--api_base`: API endpoint (default: https://api.openai.com/v1)

**Optional Arguments:**
- `--eval_model`: Judge model (default: gpt-4)
- `--max_samples`: Limit number of samples for testing
- `--output_dir`: Output directory for results

## Output

Generates two files:
- `mtbench101_results_*.json` - Detailed conversation records with judge scores
- `mtbench101_summary_*.json` - Summary statistics and metadata

## Model Configuration

The script includes a `load_model()` function with the following default settings: 

**TODO:** Customize the `load_model()` function in the script to import and initialize your model.

## Notes

- **Judge Evaluation Cost**: Uses judge model API calls (default: gpt-4) for evaluation
- **Rate Limiting**: 0.5s delay between API calls to avoid rate limits
