"""MT-Bench-101 Evaluation - Multi-turn conversational reasoning"""

import json
import sys
import os
import argparse
from pathlib import Path
from tqdm import tqdm
import torch
from transformers import AutoTokenizer
from datetime import datetime
import time
from openai import OpenAI
import httpx

def load_model(model_path):
    """
    Load model for inference.
    
    TODO: Customize this function for your testing model. You should import and load your model here
    """   
    
    return model

def load_mtbench_dataset(data_path, max_samples=None):
    dataset = []
    with open(data_path, 'r') as f:
        for line in f:
            dataset.append(json.loads(line.strip()))
    
    if max_samples:
        dataset = dataset[:max_samples]
    
    return dataset

def build_chat_messages(history, new_user_message):
    messages = []
    for turn in history:
        messages.append({"role": "user", "content": turn['user']})
        messages.append({"role": "assistant", "content": turn['bot']})
    messages.append({"role": "user", "content": new_user_message})
    return messages

def generate_response(model, tokenizer, messages, max_tokens=512):
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=2048,
    )

    input_ids = encoded.input_ids.to("cuda:0")
    attention_mask = encoded.attention_mask.to("cuda:0")

    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_ids = outputs[:, input_ids.shape[1]:]
    response = tokenizer.decode(
        generated_ids[0],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()

    if not response:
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
        response = raw_text.strip()

    return response

def evaluate_with_judge(client, reference_history, model_history, task_type, eval_model):
    eval_prompt = f"""You are evaluating a conversational AI model on a multi-turn reasoning task.

Task Type: {task_type}

Reference conversation (ground truth):
"""
    for i, turn in enumerate(reference_history, 1):
        eval_prompt += f"\nTurn {i}:\nUser: {turn['user']}\nReference Response: {turn['bot']}\n"
    
    eval_prompt += "\nModel's conversation:\n"
    for i, turn in enumerate(model_history, 1):
        eval_prompt += f"\nTurn {i}:\nUser: {turn['user']}\nModel Response: {turn['bot']}\n"
    
    eval_prompt += """
Please evaluate the model's responses across all turns on the following criteria:
1. Correctness: Does the model maintain logical consistency and provide correct answers?
2. Coherence: Does the model follow the conversation flow and remember context from previous turns?
3. Completeness: Does the model address all aspects of each question?

Rate the overall performance on a scale of 1-10, where:
- 1-3: Poor (major errors, inconsistencies, or missing information)
- 4-6: Acceptable (some errors or minor inconsistencies)
- 7-8: Good (correct and coherent with minor issues)
- 9-10: Excellent (perfect or near-perfect responses)

Respond with ONLY a JSON object in this format:
{
  "score": <number between 1-10>,
  "reasoning": "<brief explanation of the score>"
}
"""
    
    try:
        response = client.chat.completions.create(
            model=eval_model,
            messages=[
                {"role": "system", "content": "You are an expert evaluator of AI conversational models. Provide accurate and fair assessments."},
                {"role": "user", "content": eval_prompt}
            ],
            temperature=0,
        )
        
        result_text = response.choices[0].message.content.strip()
        
        if "```json" in result_text:
            result_text = result_text.split("```json")[1].split("```")[0].strip()
        elif "```" in result_text:
            result_text = result_text.split("```")[1].split("```")[0].strip()
        
        result = json.loads(result_text)
        return result['score'], result['reasoning']
    
    except Exception as e:
        return None, str(e)

def evaluate_mtbench(model, tokenizer, client, data_path, eval_model, max_samples=None):
    dataset = load_mtbench_dataset(data_path, max_samples=max_samples)
    
    results = []
    total_score = 0
    evaluated_count = 0
    
    for i, sample in enumerate(tqdm(dataset, desc="MT-Bench-101"), 1):
        task_type = sample['task']
        task_id = sample['id']
        reference_history = sample['history']
        
        model_history = []
        conversation_history = []
        
        for turn_idx, turn in enumerate(reference_history):
            user_message = turn['user']
            messages = build_chat_messages(conversation_history, user_message)
            bot_response = generate_response(model, tokenizer, messages)
            model_turn = {
                'user': user_message,
                'bot': bot_response
            }
            model_history.append(model_turn)
            conversation_history.append(model_turn)
        
        score, reasoning = evaluate_with_judge(client, reference_history, model_history, task_type, eval_model)
        if score is not None:
            total_score += score
            evaluated_count += 1
            time.sleep(0.5)
        
        result = {
            'task_id': f"{task_type}_{task_id}",
            'task_type': task_type,
            'reference_history': reference_history,
            'model_history': model_history,
            'judge_score': score,
            'judge_reasoning': reasoning
        }
        results.append(result)
    
    avg_score = total_score / evaluated_count if evaluated_count > 0 else 0

    return results, avg_score

def main():
    parser = argparse.ArgumentParser(description="Evaluate models on MT-Bench-101")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model")
    parser.add_argument("--data_path", type=str, required=True, help="Path to MT-Bench-101.jsonl")
    parser.add_argument("--api_key", type=str, required=True, help="OpenAI API key")
    parser.add_argument("--api_base", type=str, default="https://api.openai.com/v1", help="OpenAI API base URL")
    parser.add_argument("--eval_model", type=str, default="gpt-4", help="Judge model name")
    parser.add_argument("--max_samples", type=int, default=None, help="Maximum number of samples to test")
    parser.add_argument("--output_dir", type=str, default=".", help="Output directory for results")
    args = parser.parse_args()

    start_time = datetime.now()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    client = OpenAI(
        base_url=args.api_base,
        api_key=args.api_key,
        http_client=httpx.Client(
            base_url=args.api_base,
            follow_redirects=True,
        ),
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = load_model(args.model_path)

    results, avg_score = evaluate_mtbench(
        model,
        tokenizer,
        client,
        args.data_path,
        args.eval_model,
        max_samples=args.max_samples,
    )

    results_file = output_dir / f"mtbench101_results_{start_time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    end_time = datetime.now()
    duration = end_time - start_time

    score_percentage = (avg_score / 10) * 100
    summary_file = output_dir / f"mtbench101_summary_{start_time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(summary_file, 'w') as f:
        json.dump({
            "model": args.model_path,
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_seconds": duration.total_seconds(),
            "total_samples": len(results),
            "average_score": avg_score,
            "score_percentage": score_percentage,
            "results_file": str(results_file),
        }, f, indent=2)

if __name__ == '__main__':
    main()
