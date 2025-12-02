import sys
import time
import math
import torch
from torch.nn import functional as F
from hqq.core.quantize import BaseQuantizeConfig
from transformers import AutoConfig, AutoTokenizer, TextStreamer
from src.build_model import OffloadConfig, QuantConfig, build_model
from src.dp import get_cache_size
from tqdm import tqdm
import json
import os

@torch.no_grad()
def run_benchmark(model_path, input_file, output_file, n_token=64):
    size = 64
    adapgate = True
    
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    config = AutoConfig.from_pretrained(model_path)
    device = torch.device("cuda:0")

    main_size = size
    cache_strategy = get_cache_size(main_size, adapgate)

    offload_config = OffloadConfig(
        main_size=main_size,
        cache_strategy=cache_strategy,
        offload_size=config.num_hidden_layers * 8,
        buffer_size=6,
    )

    attn_config = BaseQuantizeConfig(
        nbits=4,
        group_size=64,
        quant_zero=True,
        quant_scale=True,
    )
    attn_config["scale_quant_params"]["group_size"] = 256

    ffn_config = BaseQuantizeConfig(
        nbits=2,
        group_size=16,
        quant_zero=True,
        quant_scale=True,
    )
    quant_config = QuantConfig(ffn_config=ffn_config, attn_config=attn_config)

    model = build_model(
        device=device,
        offload_config=offload_config,
        quant_config=quant_config,
        state_path=model_path,
    )
    
    if hasattr(model, 'eval'):
        try:
            model.eval()
        except:
            for param in model.parameters():
                param.requires_grad = False
    
    if adapgate:
        weight = [46.69189453125, 17.303466796875, 13.0157470703125, 7.640838623046875, 4.169464111328125, 2.2296905517578125, 1.2559890747070312, 0.8444786071777344, 0.6837844848632812, 0.5602836608886719, 0.5125999450683594, 0.4780292510986328, 0.44536590576171875, 0.4355907440185547, 0.38361549377441406, 0.30994415283203125, 0.23305416107177734, 0.1760721206665039, 0.13840198516845703, 0.1137852668762207, 0.10472536087036133, 0.09542703628540039, 0.08624792098999023, 0.07712841033935547, 0.06937980651855469, 0.06109476089477539, 0.0502467155456543, 0.042557716369628906, 0.03349781036376953, 0.025272369384765625, 0.020682811737060547, 0.02294778823852539]
        for idx, layer in enumerate(model.model.layers):
            layer.block_sparse_moe.threshold = math.sqrt(0.005/weight[idx])
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    with open(input_file, "r") as f:
        input_lines = f.readlines()
    texts = [input_lines[i].strip() for i in range(len(input_lines))]
    
    config_name = f"{n_token}"
    if input_file:
        if "16" in input_file:
            config_name = f"16_{n_token}"
        elif "128" in input_file:
            config_name = f"128_{n_token}"
        elif "64" in input_file and "16" not in input_file:
            config_name = f"64_{n_token}"
    
    config_name += f"_deterministic_{size}cache"

    prompt_lens = []
    prefill_delays = []
    decode_speeds = []
    end_to_end_speeds = []
    end_to_end_latency = []
    output_sentences = []
    output_token_lens = []
    
    for i in range(2):
        inputs = tokenizer(texts[0], return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = model.generate(
            **inputs,
            max_new_tokens=16,
            do_sample=False,
            temperature=None,
        )
    
    for i in tqdm(range(len(texts))):
        inputs = tokenizer(texts[i], return_tensors="pt")
        prompt_lens.append(len(inputs["input_ids"][0]))
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        torch.cuda.synchronize(device)
        start = time.time()
        
        outputs = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            temperature=None,
        )
        
        torch.cuda.synchronize(device)
        prefill_delays.append(time.time() - start)
        
        torch.cuda.synchronize(device)
        start = time.time()
        
        outputs = model.generate(
            **inputs,
            max_new_tokens=n_token,
            min_new_tokens=n_token,
            do_sample=False,
            temperature=None,
        )
        
        torch.cuda.synchronize(device)
        end_to_end_time = time.time() - start
        
        output_token_len = len(outputs[0]) - len(inputs["input_ids"][0])
        decoding_time = end_to_end_time - prefill_delays[i]
        decode_speed = (output_token_len - 1) / decoding_time if decoding_time > 0 else 0
        throughput = output_token_len / end_to_end_time if end_to_end_time > 0 else 0
        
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
    
    print(f"\nAdapMoE Benchmark Results:")
    print(f"Average TTFT: {avg_ttft:.2f} ms")
    print(f"Average decode speed: {avg_decode_speed:.2f} tokens/s")
    print(f"Average throughput: {avg_throughput:.2f} tokens/s")
    print(f"Average latency: {avg_latency:.2f} ms")
    
    if output_file:
        with open(output_file, "w") as f:
            for i in range(len(output_sentences)):
                f.write(output_sentences[i] + '\n')
    
    results = {
        'config_name': config_name,
        'size': size,
        'n_token': n_token,
        'avg_ttft_ms': avg_ttft,
        'avg_decode_speed': avg_decode_speed,
        'avg_throughput': avg_throughput,
        'avg_latency_ms': avg_latency,
        'output_token_lengths': output_token_lens,
        'prompt_lengths': prompt_lens,
        'adapgate': adapgate
    }
    
    results_file = f"results_{config_name}.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    return results

def main():
    import argparse
    parser = argparse.ArgumentParser(description="AdapMoE Speed Benchmark")
    
    parser.add_argument("--model", type=str, required=True, help="Path to model")
    parser.add_argument("--input-file", type=str, required=True, help="Input file for sequences")
    parser.add_argument("--output-file", type=str, help="Output file for generated sequences")
    parser.add_argument("--n-token", type=int, default=64, help="Number of tokens to generate")
    
    args = parser.parse_args()
    
    run_benchmark(args.model, args.input_file, args.output_file, args.n_token)

if __name__ == "__main__":
    main()
