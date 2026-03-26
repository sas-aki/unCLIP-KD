#!/bin/bash
# =============================================================================
# unCLIP-KD: Image Generation Script
# Generates synthetic images and CLIP embeddings using Stable unCLIP.
# =============================================================================

# GPU Configuration
export CUDA_VISIBLE_DEVICES=0,1,2

# Optional: Set HuggingFace cache directory
# export HF_HOME="/path/to/huggingface/cache"
# export HF_HUB_OFFLINE=1  # Uncomment for offline mode

# Project Settings
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_DATA_PATH="${PROJECT_ROOT}/data"

# Datasets to process
DATASETS=("CIFAR10" "CIFAR100" "STL10" "OxfordFlowers" "TinyImageNet")

# Generation parameters
SEED="${1:-42}"
TRAIN_SPLIT="train"
OUTPUT_SUFFIX="_unclip"
NUM_GPUS=3

# =============================================================================
# Main Loop
# =============================================================================
for DATASET_NAME in "${DATASETS[@]}"; do
    OUTPUT_DIR="${BASE_DATA_PATH}/${DATASET_NAME}${OUTPUT_SUFFIX}"

    echo "======================================================"
    echo "STARTING dataset: ${DATASET_NAME}"
    echo "   Reading from: ${BASE_DATA_PATH}/${DATASET_NAME} (Split: ${TRAIN_SPLIT})"
    echo "   Output directory: ${OUTPUT_DIR}"
    echo "   Seed: ${SEED}"
    echo "======================================================"

    accelerate launch --num_processes ${NUM_GPUS} \
        "${PROJECT_ROOT}/generation/generate_dataset.py" \
        --model_name "stabilityai/stable-diffusion-2-1-unclip" \
        --dataset "${DATASET_NAME}" \
        --data_path "${BASE_DATA_PATH}" \
        --output_dir "${OUTPUT_DIR}" \
        --image_size 224 \
        --device "cuda" \
        --batch_size 12 \
        --num_samples 4 \
        --num_steps 20 \
        --guidance_scale 5.0 \
        --seed ${SEED} \
        --train_split "${TRAIN_SPLIT}"

    echo "======================================================"
    echo "Completed: ${DATASET_NAME}"
    echo "======================================================"
    echo ""
done
