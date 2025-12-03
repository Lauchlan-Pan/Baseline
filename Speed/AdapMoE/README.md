# AdapMoE Speed Benchmark

## Environment Setup

```bash
# Create and activate conda environment
conda create -n moe_test python=3.9 -y
conda activate moe_test

# Install PyTorch with CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install dependencies from AdapMoE repository
pip install transformers==4.36.1 tqdm==4.66.1 numpy==1.24.4
pip install git+https://github.com/mobiusml/hqq.git@37502bea31f2969c6680c0c4a88ca74b3bb234a5
```

**Note:** AdapMoE requires the quantized model from `lavawolfiee/Mixtral-8x7B-Instruct-v0.1-offloading-demo` on HuggingFace or equivalent local path. Standard Mixtral models are not compatible.

## Usage

```bash
# Set PYTHONPATH to AdapMoE repository
export PYTHONPATH=/path/to/AdapMoE:$PYTHONPATH

# Run benchmark with quantized model
python eval_adapmoe_speed.py \
  --model /path/to/Mixtral-8x7B-Instruct-v0.1-offloading-demo \
  --input-file ../datasets/speed_test_sentences_16.txt \
  --output-file outputs.txt \
  --n-token 64
```
