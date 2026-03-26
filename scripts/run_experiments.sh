#!/bin/bash
# =============================================================================
# unCLIP-KD: Multi-Seed Experiment Script
# Runs distillation experiments across multiple seeds for reproducibility.
# =============================================================================

# GPU Configuration
export CUDA_VISIBLE_DEVICES=0,1,2

# Project Settings
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAIN_PY="${PROJECT_ROOT}/src/main.py"
LOG_DIR="${PROJECT_ROOT}/logs_seeds"
RESULTS_FILE="${LOG_DIR}/multi_seed_results_$(date +%Y%m%d_%H%M%S).txt"

# Hyperparameters
EPOCHS=200
BATCH_SIZE=128
LEARNING_RATE=0.1
NUM_WORKERS=4
EMBEDDING_DIM=1024
NUM_GEN_IMAGES=4
NUM_GPUS=3
MODEL="resnet18"

# Datasets and splits
DATASETS=("OxfordFlowers" "CIFAR10" "CIFAR100" "STL10" "TinyImageNet")
SPLITS=("train_10")

# Seeds and corresponding unclip directory suffixes
SEEDS=(
    "42" "_unclip_seed42"
    "43" "_unclip_seed43"
    "44" "_unclip_seed44"
)

# Experiment modes: (ModeName, LabelFlag, EmbWeight)
EXPERIMENT_MODES=(
    "Mode1_LabelAndEmb" "--use_synthetic_labels" "15.0"
    "Mode2_LabelOnly"   "--use_synthetic_labels" "0.0"
    "Mode3_EmbOnly"     ""                       "15.0"
)

# =============================================================================
# Main Loop
# =============================================================================
mkdir -p "$LOG_DIR"
echo "--- Multi-Seed Experiment Results $(date) ---" > "$RESULTS_FILE"
echo "--- NUM_GEN_IMAGES=${NUM_GEN_IMAGES}, MODEL=${MODEL} ---" >> "$RESULTS_FILE"
echo "" >> "$RESULTS_FILE"

cd "${PROJECT_ROOT}/src" || exit

for DATASET in "${DATASETS[@]}"; do
    for SPLIT in "${SPLITS[@]}"; do
        for ((m=0; m<${#EXPERIMENT_MODES[@]}; m+=3)); do
            MODE_NAME=${EXPERIMENT_MODES[m]}
            LABEL_FLAG=${EXPERIMENT_MODES[m+1]}
            EMB_WEIGHT=${EXPERIMENT_MODES[m+2]}

            echo "================================================================"
            echo "Running Dataset: $DATASET, Split: $SPLIT, Mode: $MODE_NAME"
            echo "================================================================"
            echo "Dataset: ${DATASET}, Split: ${SPLIT}, Mode: ${MODE_NAME}" >> "$RESULTS_FILE"

            accs=()
            for ((s=0; s<${#SEEDS[@]}; s+=2)); do
                SEED=${SEEDS[s]}
                SUFFIX=${SEEDS[s+1]}

                LOG_FILE="${LOG_DIR}/log_${DATASET}_${SPLIT}_${MODE_NAME}_Seed${SEED}.txt"

                if [ -f "$LOG_FILE" ]; then
                    echo "Skipping Seed $SEED (log already exists: $LOG_FILE)"
                else
                    echo "Starting Seed $SEED -> Suffix $SUFFIX"

                    torchrun --nproc_per_node=${NUM_GPUS} ${MAIN_PY} \
                        --model ${MODEL} \
                        --dataset ${DATASET} \
                        --train_split ${SPLIT} \
                        --epochs ${EPOCHS} \
                        --batch_size ${BATCH_SIZE} \
                        --learning_rate ${LEARNING_RATE} \
                        --num_workers ${NUM_WORKERS} \
                        --embedding_dim ${EMBEDDING_DIM} \
                        --num_gen_images_per_real ${NUM_GEN_IMAGES} \
                        --embedding_loss_weight ${EMB_WEIGHT} \
                        --unclip_dataset_suffix ${SUFFIX} \
                        --random_seed ${SEED} \
                        ${LABEL_FLAG} > "${LOG_FILE}" 2>&1
                fi

                BEST_ACC=$(grep "Best Validation Accuracy" "${LOG_FILE}" | awk '{print $7}' | tr -d '%')
                if [ -z "$BEST_ACC" ]; then
                    BEST_ACC="ERROR"
                    echo "  Seed $SEED: ERROR (Check log)"
                else
                    echo "  Seed $SEED: ${BEST_ACC}%"
                fi
                accs+=("$BEST_ACC")
            done

            echo "  Seed Results: ${accs[@]}" >> "$RESULTS_FILE"

            # Compute mean and std
            python3 -c "
import numpy as np
acc_str = '${accs[*]}'
acc_list = acc_str.split()
valid_accs = [float(x) for x in acc_list if x != 'ERROR']
if len(valid_accs) == len(acc_list) and len(valid_accs) > 0:
    mean = np.mean(valid_accs)
    std = np.std(valid_accs)
    print(f'  --> Mean +/- Std: {mean:.2f} +/- {std:.2f}')
else:
    print(f'  --> Mean +/- Std: N/A (Some seeds failed)')
            " >> "$RESULTS_FILE"

            echo "" >> "$RESULTS_FILE"
        done
    done
done

echo ""
echo "============================================================"
echo "All experiments finished."
echo "Summary saved to: ${RESULTS_FILE}"
echo "============================================================"
cat "$RESULTS_FILE"
