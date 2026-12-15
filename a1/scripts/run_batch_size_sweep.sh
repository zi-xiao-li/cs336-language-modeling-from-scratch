#!/usr/bin/env bash
set -euo pipefail

# 1. Python 模块搜索路径
export PYTHONPATH=.

# 2. 创建输出目录
mkdir -p logs checkpoints

# 3. 固定实验配置
TRAIN_DATA="data/tokenized_tinystories/tinystories_train.npy"
VALID_DATA="data/tokenized_tinystories/tinystories_valid.npy"
CONTEXT_LENGTH=256
EVAL_BATCH_SIZE=32

# BS=32 复用已有 Baseline，不重复训练
# 其余实验按照顺序依次执行
BATCH_SIZES=(1 64 128 240)
MAX_ITERS=(1280000 20000 10000 5333)
WARMUP_ITERS=(3200 50 25 13)
EVAL_INTERVALS=(32000 500 250 133)
LOG_INTERVALS=(3200 50 25 13)
SAVE_INTERVALS=(160000 2500 1250 667)

# 4. 检查 Python 脚本语法
python -m py_compile scripts/run_training_batch_size.py

# 5. 依次执行 Batch Size 实验
for i in "${!BATCH_SIZES[@]}"; do

    B="${BATCH_SIZES[$i]}"
    ITERS="${MAX_ITERS[$i]}"
    WARMUP="${WARMUP_ITERS[$i]}"
    EVAL_INTERVAL="${EVAL_INTERVALS[$i]}"
    LOG_INTERVAL="${LOG_INTERVALS[$i]}"
    SAVE_INTERVAL="${SAVE_INTERVALS[$i]}"

    EXP_NAME="bs-${B}-327m"

    echo "=================================================="
    echo "Starting ${EXP_NAME}"
    echo "Batch Size: ${B}"
    echo "Max Iters: ${ITERS}"
    echo "Training Tokens: $((B * CONTEXT_LENGTH * ITERS))"
    echo "Warmup Iters: ${WARMUP}"
    echo "Start time: $(date)"
    echo "=================================================="

    python -u scripts/run_training_batch_size.py \
        --device cuda \
        --train-data "${TRAIN_DATA}" \
        --valid-data "${VALID_DATA}" \
        --vocab-size 10000 \
        --context-length "${CONTEXT_LENGTH}" \
        --num-layers 4 \
        --d-model 512 \
        --num-heads 16 \
        --d-ff 1344 \
        --rope-theta 10000 \
        --batch-size "${B}" \
        --eval-batch-size "${EVAL_BATCH_SIZE}" \
        --max-iters "${ITERS}" \
        --lr-max 1e-3 \
        --lr-min 1e-4 \
        --beta1 0.9 \
        --beta2 0.999 \
        --eps 1e-8 \
        --weight-decay 0.01 \
        --max-grad-norm 1.0 \
        --warmup-iters "${WARMUP}" \
        --cosine-cycle-iters "${ITERS}" \
        --eval-interval "${EVAL_INTERVAL}" \
        --eval-iters 20 \
        --log-interval "${LOG_INTERVAL}" \
        --save-interval "${SAVE_INTERVAL}" \
        --checkpoint "checkpoints/${EXP_NAME}.pt" \
        --seed 42 \
        --project CS336-A1 \
        --experiment-name "${EXP_NAME}" \
        --swanlab-mode cloud \
        2>&1 | tee "logs/${EXP_NAME}.log"

    echo "=================================================="
    echo "Completed ${EXP_NAME}"
    echo "End time: $(date)"
    echo "=================================================="

done

echo "All Stage 2 Batch Size experiments completed."
echo "Finish time: $(date)"