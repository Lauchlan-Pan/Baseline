import argparse
import torch
import os
from tqdm import tqdm
from transformers import AutoTokenizer
import time

try:
    from moe_infinity import MoE
except ImportError:
    raise ImportError("Please install moe-infinity library")

import logging
logging.getLogger("transformers").setLevel(logging.ERROR)


@torch.no_grad()
def eval_speed(model_id, input_file, output_file, n_token=64):
    config = {
        "device_memory_ratio": 0.75,
        "offload_path": "./offload_cache",
    }
    device = torch.device("cuda:0")

    model = MoE(model_id, config)
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    with open(input_file, "r") as f:
        input_lines = f.readlines()
    texts = [input_lines[i].strip() for i in range(len(input_lines))]

    # Warmup runs
    print("Running warmup...")
    for _ in range(2):
        inputs = tokenizer(texts[0], return_tensors="pt")
        input_ids = inputs["input_ids"].to(device)
        try:
            _ = model.generate(
                input_ids,
                max_new_tokens=16,
                do_sample=False,
            )
        except Exception as e:
            print(f"Warmup warning: {e}")
            continue

    prompt_lens = []
    prefill_delays = []
    decode_speeds = []
    end_to_end_speeds = []
    output_token_lens = []
    output_sentences = []

    print("Starting benchmark...")
    for i in tqdm(range(len(texts))):
        try:
            inputs = tokenizer(texts[i], return_tensors="pt")
            input_ids = inputs["input_ids"].to(device)
            prompt_lens.append(len(input_ids[0]))

            # Measure TTFT
            torch.cuda.synchronize()
            start = time.time()
            _ = model.generate(
                input_ids,
                max_new_tokens=1,
                do_sample=False,
            )
            torch.cuda.synchronize()
            prefill_delays.append(time.time() - start)

            # Measure full generation
            torch.cuda.synchronize()
            start = time.time()
            outputs = model.generate(
                input_ids,
                max_new_tokens=n_token,
                min_new_tokens=n_token,
                do_sample=False,
            )
            torch.cuda.synchronize()
            end_to_end_time = time.time() - start
        except Exception as e:
            print(f"\nError processing sample {i}: {e}")
            continue

        output_token_len = len(outputs[0]) - len(input_ids[0])
        decoding_time = end_to_end_time - prefill_delays[i]
        decode_speed = (output_token_len - 1) / decoding_time if decoding_time > 0 else 0
        throughput = (output_token_len) / end_to_end_time if end_to_end_time > 0 else 0
        decode_speeds.append(decode_speed)
        end_to_end_speeds.append(throughput)
        
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        output_sentences.append(text)
        output_token_lens.append(output_token_len)

    avg_ttft = sum(prefill_delays)/len(prefill_delays) * 1000
    avg_decode_speed = sum(decode_speeds)/len(decode_speeds)
    avg_throughput = sum(end_to_end_speeds)/len(end_to_end_speeds)

    print(f"\nMoE-Infinity Benchmark Results:")
    print(f"Average TTFT: {avg_ttft:.2f} ms")
    print(f"Average decode speed: {avg_decode_speed:.2f} tokens/s")
    print(f"Average throughput: {avg_throughput:.2f} tokens/s")

    if output_file:
        with open(output_file, "w") as f:
            for i in range(len(output_sentences)):
                f.write(output_sentences[i] + '\n')


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    parser = argparse.ArgumentParser(description="MoE-Infinity Speed Benchmark")
    
    parser.add_argument("--model", type=str, required=True, help="Path to model")
    parser.add_argument("--input-file", type=str, required=True, help="Input file for sequences")
    parser.add_argument("--output-file", type=str, help="Output file for generated sequences")
    parser.add_argument("--n-token", type=int, default=64, help="Number of tokens to generate")

    args = parser.parse_args()

    eval_speed(args.model, args.input_file, args.output_file, args.n_token)
