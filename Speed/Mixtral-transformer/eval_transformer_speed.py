import time
import os
from tqdm import tqdm
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
import sys
import torch

@torch.no_grad()
def eval_speed():
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    device_map = {
        "model.embed_tokens": 0,
        "model.layers.0": 0,
        "model.layers.1": 0,
        "model.layers.2": 0,
        "model.layers.3": 0,
        "model.layers.4": 1,
        "model.layers.5": 1,
        "model.layers.6": 1,
        "model.layers.7": 1,
        "model.layers.8": 2,
        "model.layers.9": 2,
        "model.layers.10": 2,
        "model.layers.11": 2,
        "model.layers.12": 3,
        "model.layers.13": 3,
        "model.layers.14": 3,
        "model.layers.15": 3,
        "model.layers.16": 4,
        "model.layers.17": 4,
        "model.layers.18": 4,
        "model.layers.19": 4,
        "model.layers.20": 5,
        "model.layers.21": 5,
        "model.layers.22": 5,
        "model.layers.23": 5,
        "model.layers.24": 6,
        "model.layers.25": 6,
        "model.layers.26": 6,
        "model.layers.27": 6,
        "model.layers.28": 7,
        "model.layers.29": 7,
        "model.layers.30": 7,
        "model.layers.31": 7,
        "model.norm": 7,
        "lm_head": 7,
    }

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float32,
        trust_remote_code=True,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )

    model.eval()

    with open(args.input_file, "r") as f:
        input_lines = f.readlines()
    texts = [input_lines[i].strip() for i in range(len(input_lines))]

    for i in range(2):
        inputs = tokenizer(texts[0], return_tensors="pt")
        inputs = {k: v.to("cuda:0") for k, v in inputs.items()}
        _ = model.generate(
                **inputs,
                max_new_tokens=16,
                do_sample=False,
                temperature=None,
            )

    prompt_lens = []
    prefill_delays = []
    decode_speeds = []
    end_to_end_speeds = []
    end_to_end_latency = []
    output_sentences = []
    output_token_lens = []

    for i in tqdm(range(len(texts))):
        inputs = tokenizer(texts[i], return_tensors="pt")
        prompt_lens.append(len(inputs["input_ids"][0]))
        inputs = {k: v.to("cuda:0") for k, v in inputs.items()}

        for gpu_id in range(8):
            torch.cuda.synchronize(gpu_id)
        start = time.time()
        outputs = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            temperature=None,
        )
        for gpu_id in range(8):
            torch.cuda.synchronize(gpu_id)
        prefill_delays.append(time.time()-start)

        for gpu_id in range(8):
            torch.cuda.synchronize(gpu_id)
        start = time.time()
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.n_token,
            min_new_tokens=args.n_token,
            do_sample=False,
            temperature=None,
        )
        for gpu_id in range(8):
            torch.cuda.synchronize(gpu_id)
        end_to_end_time = time.time()-start

        output_token_len = len(outputs[0])-len(inputs["input_ids"][0])
        decoding_time = end_to_end_time - prefill_delays[i]
        decode_speed = (output_token_len-1)/decoding_time if decoding_time > 0 else 0
        throughput = (output_token_len)/end_to_end_time if end_to_end_time > 0 else 0
        decode_speeds.append(decode_speed)
        end_to_end_speeds.append(throughput)
        end_to_end_latency.append(end_to_end_time)
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        output_sentences.append(text)
        output_token_lens.append(output_token_len)

    avg_ttft = sum(prefill_delays)/len(prefill_delays) * 1000
    avg_decode_speed = sum(decode_speeds)/len(decode_speeds)
    avg_throughput = sum(end_to_end_speeds)/len(end_to_end_speeds)
    avg_latency = sum(end_to_end_latency)/len(end_to_end_latency) * 1000
    
    print(f"\nTransformer Benchmark Results:")
    print(f"Average TTFT: {avg_ttft:.2f} ms")
    print(f"Average decode speed: {avg_decode_speed:.2f} tokens/s")
    print(f"Average throughput: {avg_throughput:.2f} tokens/s")
    print(f"Average latency: {avg_latency:.2f} ms")

    if args.output_file:
        with open(args.output_file, "w") as f:
            for i in range(len(output_sentences)):
                f.write(output_sentences[i] + '\n')


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Transformer Speed Benchmark")

    parser.add_argument("--model", type=str, required=True, help="Path to model")
    parser.add_argument("--input-file", type=str, required=True, help="Input file for sequences")
    parser.add_argument("--output-file", type=str, help="Output file for generated sequences")
    parser.add_argument("--n-token", type=int, default=64, help="Number of tokens to generate")
    
    args = parser.parse_args()

    eval_speed()
