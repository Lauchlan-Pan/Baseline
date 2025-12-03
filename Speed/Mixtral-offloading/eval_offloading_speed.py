import time
from transformers import AutoConfig, AutoTokenizer
import torch
import os

try:
    from src.build_model import OffloadConfig, QuantConfig, build_model
except ImportError:
    raise ImportError("Please install mixtral-offloading and set PYTHONPATH accordingly")

from hqq.core.quantize import BaseQuantizeConfig
from tqdm import tqdm


@torch.no_grad()
def init_build_model(model_path):
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    device = torch.device("cuda:0")

    offload_per_layer = 4
    offload_config = OffloadConfig(
        main_size=config.num_hidden_layers * (config.num_local_experts - offload_per_layer),
        offload_size=config.num_hidden_layers * offload_per_layer,
        buffer_size=4,
        offload_per_layer=offload_per_layer,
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
        quant_config=quant_config,
        offload_config=offload_config,
        state_path=model_path,
    )
    return model


@torch.no_grad()
def eval_speed(model_path, input_file, output_file, n_token=64):
    model = init_build_model(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    with open(input_file, "r") as f:
        input_lines = f.readlines()
    texts = [input_lines[i].strip() for i in range(len(input_lines))]

    device = torch.device("cuda:0")
    
    for i in range(2):
        inputs = tokenizer(texts[0], return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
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
    output_token_lens = []
    output_sentences = []

    for i in tqdm(range(len(texts))):
        inputs = tokenizer(texts[i], return_tensors="pt")
        prompt_lens.append(len(inputs["input_ids"][0]))
        inputs = {k: v.to(device) for k, v in inputs.items()}

        torch.cuda.synchronize()
        start = time.time()
        outputs = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            temperature=None,
        )
        torch.cuda.synchronize()
        prefill_delays.append(time.time()-start)
        
        torch.cuda.synchronize()
        start = time.time()
        outputs = model.generate(
            **inputs,
            max_new_tokens=n_token,
            min_new_tokens=n_token,
            do_sample=False,
            temperature=None,
        )
        torch.cuda.synchronize()
        end_to_end_time = time.time()-start

        output_token_len = len(outputs[0])-len(inputs["input_ids"][0])
        decoding_time = end_to_end_time - prefill_delays[i]
        decode_speed = (output_token_len-1)/decoding_time if decoding_time > 0 else 0
        throughput = (output_token_len)/end_to_end_time if end_to_end_time > 0 else 0
        decode_speeds.append(decode_speed)
        end_to_end_speeds.append(throughput)
        
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        output_sentences.append(text)
        output_token_lens.append(output_token_len)

    avg_ttft = sum(prefill_delays)/len(prefill_delays) * 1000
    avg_decode_speed = sum(decode_speeds)/len(decode_speeds)
    avg_throughput = sum(end_to_end_speeds)/len(end_to_end_speeds)

    print(f"\nOffloading Benchmark Results:")
    print(f"Average TTFT: {avg_ttft:.2f} ms")
    print(f"Average decode speed: {avg_decode_speed:.2f} tokens/s")
    print(f"Average throughput: {avg_throughput:.2f} tokens/s")

    if output_file:
        with open(output_file, "w") as f:
            for i in range(len(output_sentences)):
                f.write(output_sentences[i] + '\n')


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Mixtral Offloading Speed Benchmark")
    
    parser.add_argument("--model", type=str, required=True, help="Path to model")
    parser.add_argument("--input-file", type=str, required=True, help="Input file for sequences")
    parser.add_argument("--output-file", type=str, help="Output file for generated sequences")
    parser.add_argument("--n-token", type=int, default=64, help="Number of tokens to generate")
    
    args = parser.parse_args()

    eval_speed(args.model, args.input_file, args.output_file, args.n_token)
