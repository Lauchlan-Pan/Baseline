# BigCodeBench Evaluation

## Download Dataset

Download the BigCodeBench dataset from [bigcode/bigcodebench on HuggingFace](https://huggingface.co/datasets/bigcode/bigcodebench).

## Generate Code
```bash
python eval_bigcode.py --model_path <model> --output_dir <dir>
```

## Evaluate
```bash
python judge_bigcodebench.py <predictions_file>
```