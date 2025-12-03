"""
HumanEval FAST Evaluation - Code generation with execution testing
Evaluates 164 samples (all HumanEval problems)
"""

import json
import gzip
import sys
import os
import tempfile
import argparse
from pathlib import Path
from tqdm import tqdm
import torch
from transformers import AutoTokenizer
from datetime import datetime

def load_model(model_path):
    """
    Load model for inference.
    
    TODO: Customize this function for your testing model. You should import and load your model here
    """   
    
    return model

def load_humaneval_dataset(data_path):
    """Load HumanEval dataset"""
    dataset = []
    with gzip.open(data_path, 'rt', encoding='utf-8') as f:
        for line in f:
            dataset.append(json.loads(line.strip()))
    return dataset

def fix_indentation(code):
    """
    Fix indentation for HumanEval completions.
    Ensures all lines are properly indented for function body (4 spaces).
    """
    if not code.strip():
        return code
    
    lines = code.split('\n')
    fixed_lines = []
    
    for line in lines:
        stripped = line.lstrip()
        if not stripped:  
            fixed_lines.append('')
            continue
        
        indent_count = len(line) - len(stripped)
        
        if indent_count == 0:
            fixed_lines.append('    ' + stripped)
        elif indent_count < 4:
            fixed_lines.append('    ' + stripped)
        else:
            fixed_lines.append(line)
    
    return '\n'.join(fixed_lines)

def evaluate_humaneval(model, tokenizer, data_path, max_samples=None):
    """Fast HumanEval evaluation"""
    dataset = load_humaneval_dataset(data_path)
    if max_samples:
        dataset = dataset[:max_samples]
    predictions = []

    for i, sample in enumerate(tqdm(dataset, desc="HumanEval"), 1):
        task_id = sample['task_id']
        prompt = sample['prompt']
        formatted_prompt = prompt
        input_ids = tokenizer(formatted_prompt, return_tensors="pt", truncation=True, max_length=1024).input_ids.to("cuda:0")

        with torch.no_grad():
            outputs = model.generate(
                input_ids,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated_ids = outputs[:, input_ids.shape[1]:]
        generated_code = tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()

        lines = generated_code.split('\n')
        code_lines = []
        for line in lines:
            if line.strip().startswith('def ') and len(code_lines) > 0:
                break
            if line.strip().startswith('class '):
                break
            code_lines.append(line)

        completion = '\n'.join(code_lines)
        completion = fix_indentation(completion)
        predictions.append({
            'task_id': task_id,
            'completion': completion
        })

    print(f"Generated code for all {len(dataset)} samples")

    return predictions

def run_humaneval_evaluation(predictions):
    """Run official HumanEval evaluation"""

    try:
        from human_eval.data import write_jsonl
        from human_eval.evaluation import evaluate_functional_correctness

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            predictions_file = f.name
            write_jsonl(predictions_file, predictions)

        results = evaluate_functional_correctness(
            sample_file=predictions_file,
            k=[1],
            n_workers=4,
            timeout=3.0,
        )

        os.remove(predictions_file)
        return results

    except Exception as e:
        print(f"Error running evaluation: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    parser = argparse.ArgumentParser(description="Evaluate models on HumanEval")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model")
    parser.add_argument("--data_path", type=str, required=True, help="Path to HumanEval.jsonl.gz")
    parser.add_argument("--output_dir", type=str, default=".", help="Output directory")
    parser.add_argument("--max_samples", type=int, default=None, help="Limit number of samples for testing")
    args = parser.parse_args()

    start_time = datetime.now()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = load_model(args.model_path)

    predictions = evaluate_humaneval(model, tokenizer, args.data_path, max_samples=args.max_samples)

    predictions_file = output_dir / f"humaneval_predictions_{start_time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    from human_eval.data import write_jsonl
    write_jsonl(str(predictions_file), predictions)
    print(f"Predictions saved: {predictions_file}")

    if args.max_samples is None:
        results = run_humaneval_evaluation(predictions)
    else:
        print(f"Evaluation skipped (partial dataset). Run on all 164 samples for evaluation.")
        results = None

    end_time = datetime.now()
    duration = end_time - start_time

    results_file = output_dir / f"humaneval_results_{start_time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_file, 'w') as f:
        json.dump({
            "model": args.model_path,
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_seconds": duration.total_seconds(),
            "results": results if results else "evaluation_failed"
        }, f, indent=2)

if __name__ == '__main__':
    main()
