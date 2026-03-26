# unCLIP-KD

Official implementation of **"unCLIP-KD: A Generative Knowledge Distillation Framework Conditioned on CLIP Representations"**.

Submitted to *Neurocomputing*.

## Overview

unCLIP-KD is a generative knowledge distillation framework that leverages Stable unCLIP to generate synthetic training images conditioned on CLIP image embeddings. The framework trains student models to jointly predict class labels and CLIP embedding vectors, enabling effective knowledge transfer from a pre-trained CLIP teacher to smaller student models.

### Key Features
- **CLIP-conditioned image generation** using Stable unCLIP (image-to-image)
- **Dual-head student architecture** with classification and embedding projection heads
- **Multiple distillation modes**: label-only, embedding-only, or combined training
- **Multi-architecture support**: ResNet-18, ViT-Small, AlexNet, ConvNetV3, MobileNetV2

## Repository Structure

```
unCLIP-KD/
├── src/                       # Distillation training code
│   ├── main.py                # Main training entry point (DDP)
│   ├── model.py               # Student model architectures
│   ├── trainer.py             # Training and validation loop
│   └── dataset.py             # Dataset for real + generated images
├── generation/                # Synthetic image generation
│   ├── generate_dataset.py    # Main generation script
│   ├── sampling.py            # unCLIP sampling function
│   ├── sampling_functions.py  # Low-level diffusion utilities
│   └── customdataset.py       # Generic dataset wrapper
├── scripts/                   # Shell scripts
│   ├── run_distillation.sh    # Run distillation training
│   ├── generate_images.sh     # Generate synthetic images
│   └── run_experiments.sh     # Multi-seed experiments
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

```bash
git clone https://github.com/sas-aki/unCLIP-KD.git
cd unCLIP-KD
pip install -r requirements.txt
```

## Dataset Preparation

Organize your datasets in ImageFolder format under the `data/` directory:

```
data/
├── CIFAR10/
│   ├── train/
│   │   ├── airplane/
│   │   ├── automobile/
│   │   └── ...
│   └── val/
│       ├── airplane/
│       └── ...
├── CIFAR100/
│   ├── train/
│   └── val/
└── ...
```

Supported datasets: CIFAR-10, CIFAR-100, STL-10, OxfordFlowers102, TinyImageNet, EuroSAT.

## Usage

### Step 1: Generate Synthetic Images

Generate CLIP-conditioned synthetic images and their embeddings using Stable unCLIP:

```bash
# Generate for a single dataset
accelerate launch --num_processes 3 generation/generate_dataset.py \
    --dataset CIFAR10 \
    --data_path ./data \
    --output_dir ./data/CIFAR10_unclip \
    --model_name stabilityai/stable-diffusion-2-1-unclip \
    --batch_size 12 \
    --num_samples 4 \
    --num_steps 20 \
    --guidance_scale 5.0 \
    --seed 42

# Or generate for all datasets at once
bash scripts/generate_images.sh
```

This creates:
- `data/CIFAR10_unclip/unclip/` — Generated images (PNG)
- `data/CIFAR10_unclip/unclip_embeddings/` — CLIP embeddings (PT)

### Step 2: Run Distillation Training

Train a student model using real images + generated images with CLIP embedding distillation:

```bash
# Single experiment
export CUDA_VISIBLE_DEVICES=0,1
torchrun --nproc_per_node=2 src/main.py \
    --model resnet18 \
    --dataset CIFAR10 \
    --data_root ./data \
    --epochs 200 \
    --batch_size 128 \
    --learning_rate 0.1 \
    --embedding_dim 1024 \
    --num_gen_images_per_real 4 \
    --embedding_loss_weight 15.0 \
    --use_synthetic_labels

# Run all datasets and modes
bash scripts/run_distillation.sh
```

### Step 3: Multi-Seed Experiments

For reproducibility evaluation across multiple seeds:

```bash
bash scripts/run_experiments.sh
```

## Training Modes

| Mode | Classification Loss | Embedding Loss | Flag |
|------|-------------------|----------------|------|
| Mode 1 (Label+Emb) | Real + Synthetic | ✓ | `--use_synthetic_labels --embedding_loss_weight 15.0` |
| Mode 2 (Label Only) | Real + Synthetic | ✗ | `--use_synthetic_labels --embedding_loss_weight 0.0` |
| Mode 3 (Emb Only) | Real Only | ✓ | `--embedding_loss_weight 15.0` |

## Supported Architectures

| Model | `--model` flag | Parameters |
|-------|---------------|------------|
| PreAct-SE-ResNet-18 | `resnet18` | ~11.7M |
| ViT-Small-Patch16 | `vit_s_16` | ~22.4M |
| AlexNet | `alexnet` | ~57.0M |
| ConvNetV3 | `convnetv3` | ~1.3M |
| MobileNetV2 | `mobilenet` | ~3.5M |

## Requirements

- Python >= 3.8
- PyTorch >= 1.13
- CUDA-compatible GPU(s)
- See `requirements.txt` for full dependency list

## Citation

```bibtex
@article{unclip-kd,
  title={unCLIP-KD: A Generative Knowledge Distillation Framework Conditioned on CLIP Representations},
  journal={Neurocomputing},
  year={2025}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
