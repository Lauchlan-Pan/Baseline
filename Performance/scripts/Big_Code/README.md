# BigCodeBench Evaluation

## Download Dataset

Dataset is automatically downloaded via the `bigcodebench` library.

## Dependencies

```bash
pip install bigcodebench
```

## Generate Code

```bash
python eval_bigcode.py \
    --model_path <model> \
    --output_dir <dir> \
    --subset <full|hard> \
    --split <instruct|complete> \
    --max_samples <N> \
    --no-eval
```

**Arguments:**
- `--subset`: `full` or `hard` (default: hard)
- `--split`: `instruct` or `complete` (default: instruct)
- `--max_samples`: Limit samples for quick testing (e.g., 2 for validation)
- `--no-eval`: Skip execution evaluation, only generate code (faster)

**Note:** When using `--max_samples`, evaluation is automatically skipped. Remove the flag to evaluate all samples.

## Evaluate Generated Code

To run execution tests on generated predictions:

```bash
python judge_bigcodebench.py <predictions_file>
```

## Model Configuration

The script includes a `load_model()` function with the following default settings: 

**TODO:** Customize the `load_model()` function in the script to import and initialize your model.

## Notes

- **Code Extraction**: Automatically extracts code from markdown code blocks
- **Evaluation Warning**: Full evaluation with code execution can take a long time. Use `--no-eval` for quick code generation testing.