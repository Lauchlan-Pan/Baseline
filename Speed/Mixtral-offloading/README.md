# Mixtral-Offloading Speed Benchmark

## Environment Setup

```bash
# Create and activate conda environment 
conda create -n moe_test python=3.9 -y
conda activate moe_test

# Install PyTorch with CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install dependencies
pip install transformers==4.36.1 tqdm==4.66.1 numpy==1.24.4

# Install HQQ library 
pip install git+https://github.com/mobiusml/hqq.git@37502bea31f2969c6680c0c4a88ca74b3bb234a5
```

**Note:** This benchmark requires the quantized model compatible with the offloading framework (`Mixtral-8x7B-Instruct-v0.1-offloading-demo`). The mixtral-offloading repository must be available and set in `PYTHONPATH`.

## Usage

```bash
# Set PYTHONPATH to mixtral-offloading repository
export PYTHONPATH=/path/to/mixtral-offloading:$PYTHONPATH

# Run benchmark with offloading-compatible model
python eval_offloading_speed.py \
  --model /path/to/Mixtral-8x7B-Instruct-v0.1-offloading-demo \
  --input-file ../datasets/speed_test_sentences_16.txt \
  --output-file outputs.txt \
  --n-token 64
```
