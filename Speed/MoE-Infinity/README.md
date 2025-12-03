# MoE-Infinity Speed Benchmark

## Prerequisites

**Important:** To the best of our knowledge, the MoE-Infinity framework requires modifications to function correctly with the model variants used in this benchmark. Before running this benchmark script, please ensure:

1. **Import Compatibility Fix Required**
In the MoE-Infinity repository, modify the import statement in `moe_infinity/models/mixtral/modeling_mixtral.py` to correctly reference the `MixtralBlockSparseTop2MLP` class from the Transformers library.

There are also runtime errors during model inference if you directly use the default Infinity model. It is a problem of Infinity's orignal code structure. You may need to apply additional fixes for their code. We recommend consulting the MoE-Infinity repository for the latest compatibility updates and fixes. 

## Environment Setup (For Reference)

```bash
# Create conda environment with Python 3.10
conda create -n moe_test python=3.10 -y
conda activate moe_test

# Install PyTorch with CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install MoE-Infinity from source
cd /path/to/MoE-Infinity
pip install -e .
pip install transformers==4.37.2 peft==0.7.1
```

**Important:** Use single GPU operation only.

## Usage

```bash
# Set to use single GPU
export CUDA_VISIBLE_DEVICES=0

python eval_moe_infinity_speed.py \
  --model /path/to/Mixtral-8x7B-Instruct-v0.1-offloading-demo \
  --input-file ../datasets/speed_test_sentences_16.txt \
  --output-file outputs.txt \
  --n-token 64
```
