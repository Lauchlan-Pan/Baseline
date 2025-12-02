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

    num_gpus = torch.cuda.device_count()
    config = AutoConfig.from_pretrained(args.model)
    num_layers = config.num_hidden_layers
    layers_per_gpu = num_layers // num_gpus
    
    device_map = {"model.embed_tokens": 0}
    
    for layer_idx in range(num_layers):
        gpu_id = layer_idx // layers_per_gpu
        if gpu_id >= num_gpus:
            gpu_id = num_gpus - 1
        device_map[f"model.layers.{layer_idx}"] = gpu_id
    
    device_map["model.norm"] = num_gpus - 1
    device_map["lm_head"] = num_gpus - 1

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
        inputs = tokenizer(texts[i], return_tensors="pt")
        prompt_lens.append(len(inputs["input_ids"][0]))
        inputs = {k: v.to("cuda:0") for k, v in inputs.items()}

        for gpu_id in range(num_gpus):
            torch.cuda.synchronize(gpu_id)
        start = time.time()
        outputs = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            temperature=None,
        )
        for gpu_id in range(num_gpus):
            torch.cuda.synchronize(gpu_id)
        prefill_delays.append(time.time()-start)

        for gpu_id in range(num_gpus):
            torch.cuda.synchronize(gpu_id)
        start = time.time()
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.n_token,
            min_new_tokens=args.n_token,
            do_sample=False,
            temperature=None,
        )
        for gpu_id in range(num_gpus):
            torch.cuda.synchronize(gpu_id)ghput:.2f} tokens/s")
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
