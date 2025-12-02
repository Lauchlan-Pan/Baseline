"""
BigCodeBench Evaluation - Code generation with execution testing
Evaluates code generation tasks from BigCodeBench
"""

import json
import sys
import os
from tqdm import tqdm
import torch
from transformers import AutoTokenizer
from datetime import datetime
from pathlib import Path

# TODO: Import your custom model loading function
# from your_model_module import load_model

# Configuration
DEFAULT_SYSTEM_PROMPT = (
    "You are an expert Python developer. "
    "Write only the requested function implementation without extra commentary."
)

def encode_prompt(tokenizer, prompt, max_length=2048, system_prompt=None, use_chat_template=False):
    """Tokenize either a plain prompt or a chat-style prompt."""
    if use_chat_template:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
    return tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )

def load_bigcodebench_dataset(subset="full", split="instruct"):
    """Load BigCodeBench dataset"""
    try:
        from bigcodebench.data import get_bigcodebench
    except ImportError:
        raise ImportError(
            "bigcodebench not installed. Please install it via: "
            "pip install bigcodebench"
        )
    dataset = get_bigcodebench(subset=subset)
    return dataset

def evaluate_bigcodebench(model, tokenizer, subset="full", split="instruct", max_samples=None, system_prompt=None):
    """Evaluate model on BigCodeBench"""
    dataset = load_bigcodebench_dataset(subset=subset, split=split)
    if max_samples:
        tasks = list(dataset.items())[:max_samples]
        dataset = dict(tasks)
    predictions = []

    for i, (task_id, task) in enumerate(tqdm(dataset.items(), desc="Generating"), 1):
        is_instruct = split == "instruct"
        if is_instruct:
            formatted_prompt = format_prompt_instruct(task)
            encoded = encode_prompt(
                tokenizer,
                formatted_prompt,
                use_chat_template=True,
                system_prompt=system_prompt or DEFAULT_SYSTEM_PROMPT,
            )
        else:
            formatted_prompt = format_prompt_complete(task)
            encoded = encode_prompt(tokenizer, formatted_prompt)
        input_ids = encoded.input_ids.to("cuda:0")
        attention_mask = encoded.attention_mask.to("cuda:0")

        with torch.no_grad():
            outputs = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                temperature=0.0,
            )

        generated_ids = outputs[:, input_ids.shape[1]:]
        generated_code = tokenizer.decode(
            generated_ids[0],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()

        if not generated_code:
            raw_text = tokenizer.decode(
                generated_ids[0],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            for token_id, token_str in (
                (tokenizer.eos_token_id, tokenizer.eos_token),
                (tokenizer.pad_token_id, tokenizer.pad_token),
            ):
                if token_id is not None and token_str is not None:
                    raw_text = raw_text.replace(token_str, "")
            generated_code = raw_text.strip()

        if "```python" in generated_code:
            code_parts = generated_code.split("```python")
            if len(code_parts) > 1:
                generated_code = code_parts[1].split("```")[0].strip()
        elif "```" in generated_code:
            code_parts = generated_code.split("```")
            if len(code_parts) > 1:
                generated_code = code_parts[1].split("```")[0].strip()

        predictions.append({
            'task_id': task_id,
            'solution': generated_code
        })

    print(f"\n✓ Generated code for all {len(dataset)} tasks")
    print("="*80)
    sys.stdout.flush()

    return predictions

def run_bigcodebench_evaluation(predictions, predictions_file, subset="full"):
    """Run BigCodeBench evaluation"""
    try:
        from bigcodebench.evaluate import evaluate
    except ImportError:
        print("bigcodebench.evaluate not available.")
        print(f"Install bigcodebench and run: bigcodebench.evaluate --samples {predictions_file} --subset {subset}")
        return None

    try:
        with open(predictions_file, 'w') as f:
            for pred in predictions:
                f.write(json.dumps(pred) + '\n')
        return evaluate(predictions_file=predictions_file, subset=subset)

    except Exception as e:
        print(f"Error during evaluation: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    start_time = datetime.now()

    import argparse
    parser = argparse.ArgumentParser(description="Evaluate models on BigCodeBench")
    parser.add_argument("--subset", type=str, default="hard", choices=["full", "hard"], help="BigCodeBench subset")
    parser.add_argument("--split", type=str, default="instruct", choices=["instruct", "complete"], help="Evaluation split")
    parser.add_argument("--max_samples", type=int, default=None, help="Maximum number of samples to test")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model")
    parser.add_argument("--output_dir", type=str, default=".", help="Output directory for results")
    parser.add_argument("--system_prompt", type=str, default=None, help="Custom system prompt")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"BigCodeBench Evaluation - {args.subset.upper()} Subset ({args.split} mode)")
    print(f"Model: {args.model_path}")
    print(f"Output Dir: {output_dir}")
    print(f"Start Time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    if args.max_samples:
        print(f"Max Samples: {args.max_samples}")

    print("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # TODO: Replace with your custom model loading
    # model = load_model(args.model_path)
    raise NotImplementedError(
        "Please implement model loading. "
        "The model should support .generate() method compatible with transformers."
    )

    # Generate code
    system_prompt = args.system_prompt or DEFAULT_SYSTEM_PROMPT
    predictions = evaluate_bigcodebench(
        model,
        tokenizer,
        subset=args.subset,
        split=args.split,
        max_samples=args.max_samples,
        system_prompt=system_prompt,
    )

    # Save predictions
    predictions_file = output_dir / f"bigcodebench_{args.subset}_{args.split}_predictions_{start_time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    with open(predictions_file, 'w') as f:
        for pred in predictions:
            f.write(json.dumps(pred) + '\n')

    # Run evaluation
    results = run_bigcodebench_evaluation(predictions, str(predictions_file), subset=args.subset)

    end_time = datetime.now()
    duration = end_time - start_time

    # Save results metadata
    results_file = output_dir / f"bigcodebench_{args.subset}_{args.split}_metadata_{start_time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_file, 'w') as f:
        json.dump({
            "model": args.model_path,
            "subset": args.subset,
            "split": args.split,
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_seconds": duration.total_seconds(),
            "total_tasks": len(predictions),
            "predictions_file": str(predictions_file),
            "system_prompt": system_prompt,
        }, f, indent=2)

if __name__ == '__main__':
    main()