#!/bin/bash
# =============================================================================
# unCLIP-KD: Distillation Training Script
# =============================================================================

# GPU Configuration
export CUDA_VISIBLE_DEVICES=0,1

# Project Settings
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAIN_PY="${PROJECT_ROOT}/src/main.py"
LOG_DIR="${PROJECT_ROOT}/logs"
RESULTS_FILE="${LOG_DIR}/results_$(date +%Y%m%d_%H%M%S).txt"

# Hyperparameters
EPOCHS=200
BATCH_SIZE=128
LEARNING_RATE=0.1
NUM_WORKERS=4
EMBEDDING_DIM=1024
NUM_GEN_IMAGES=4
MODEL_NAME="resnet18"

# Count GPUs
NUM_GPUS=$(echo $CUDA_VISIBLE_DEVICES | tr -cd ',' | wc -c)
NUM_GPUS=$((NUM_GPUS + 1))

# Datasets and splits
DATASETS=("CIFAR10" "CIFAR100" "STL10" "OxfordFlowers" "TinyImageNet")
SPLITS=("train")

# Experiment modes: (ModeName, LabelFlag, EmbWeight)
EXPERIMENT_MODES=(
    "Mode1_LabelAndEmb" "--use_synthetic_labels" "15.0"
    "Mode2_LabelOnly"   "--use_synthetic_labels" "0.0"
    "Mode3_EmbOnly"     ""                       "15.0"
)

# =============================================================================
# Reset flag
# =============================================================================
if [ "$1" == "--reset" ]; then
    echo "Clearing all previous logs..."
    rm -f "${LOG_DIR}"/log_*.txt
    rm -f "${LOG_DIR}"/results_*.txt
fi

# =============================================================================
# Main Loop
# =============================================================================
mkdir -p "$LOG_DIR"
echo "--- Experiment Results $(date) ---" > "$RESULTS_FILE"
echo "--- NUM_GEN_IMAGES=${NUM_GEN_IMAGES}, MODEL=${MODEL_NAME} ---" >> "$RESULTS_FILE"
echo "" >> "$RESULTS_FILE"

cd "${PROJECT_ROOT}/src" || exit

for DATASET in "${DATASETS[@]}"; do
    for SPLIT in "${SPLITS[@]}"; do
        for ((i=0; i<${#EXPERIMENT_MODES[@]}; i+=3)); do
            MODE_NAME=${EXPERIMENT_MODES[i]}
            LABEL_FLAG=${EXPERIMENT_MODES[i+1]}
            EMB_WEIGHT=${EXPERIMENT_MODES[i+2]}

            LOG_FILE="${LOG_DIR}/log_${MODEL_NAME}_${DATASET}_${SPLIT}_${MODE_NAME}_Gen${NUM_GEN_IMAGES}.txt"

            if [ "$1" != "--reset" ] && [ -f "$LOG_FILE" ]; then
                echo "============================================================"
                echo "SKIPPING: Model=[${MODEL_NAME}], Dataset=[${DATASET}], Split=[${SPLIT}], Mode=[${MODE_NAME}]"
                echo "   Log file already exists: ${LOG_FILE}"
                echo "============================================================"
            else
                echo "============================================================"
                echo "STARTING: Model=[${MODEL_NAME}], Dataset=[${DATASET}], Split=[${SPLIT}], Mode=[${MODE_NAME}]"
                echo "   Log file: ${LOG_FILE}"
                echo "============================================================"

                torchrun --nproc_per_node=${NUM_GPUS} --master_port 29501 ${MAIN_PY} \
                    --model ${MODEL_NAME} \
                    --dataset ${DATASET} \
                    --train_split ${SPLIT} \
                    --epochs ${EPOCHS} \
                    --batch_size ${BATCH_SIZE} \
                    --learning_rate ${LEARNING_RATE} \
                    --num_workers ${NUM_WORKERS} \
                    --embedding_dim ${EMBEDDING_DIM} \
                    --num_gen_images_per_real ${NUM_GEN_IMAGES} \
                    --embedding_loss_weight ${EMB_WEIGHT} \
                    ${LABEL_FLAG} > "${LOG_FILE}" 2>&1
            fi

            # Extract best accuracy
            BEST_ACC=$(grep "Best Validation Accuracy" "${LOG_FILE}" | awk '{print $7}' | tr -d '%')

            if [ -z "$BEST_ACC" ]; then
                BEST_ACC="ERROR (See log)"
            else
                echo "   Result: Best Accuracy: ${BEST_ACC}%"
                BEST_ACC="${BEST_ACC}%"
            fi

            echo "Model: ${MODEL_NAME}, Dataset: ${DATASET}, Split: ${SPLIT}, Mode: ${MODE_NAME}, Gen: ${NUM_GEN_IMAGES} -> Best Accuracy: ${BEST_ACC}" >> "$RESULTS_FILE"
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
