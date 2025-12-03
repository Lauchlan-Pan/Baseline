# Transformer Speed Benchmark

## Environment Setup

```bash
# Create and activate conda environment
conda create -n moe_test python=3.10 -y
conda activate moe_test

# Install PyTorch with CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install transformers and dependencies
pip install transformers tqdm accelerate
```

**Note:** This benchmark uses standard HuggingFace transformers library with multi-GPU parallelism. Ensure you have sufficient GPU memory for the Mixtral-8x7B model (~47B parameters). Always refer to the [Mixtral-transformer repository](https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1) for the latest model and setup instructions.

## Sample Usage of running (16, 64) benchmark

```bash
python eval_transformer_speed.py \
  --model /path/to/Mixtral-8x7B-Instruct-v0.1 \
  --input-file ../datasets/speed_test_sentences_16.txt \
  --output-file outputs.txt \
  --n-token 64
```
