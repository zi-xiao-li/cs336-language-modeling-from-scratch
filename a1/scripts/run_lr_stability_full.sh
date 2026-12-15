#!/usr/bin/env bash

set -euo pipefail

# ==================================================
# 1. 初始化运行环境
# ==================================================

# 从 a1 根目录执行，确保 Python 能找到 cs336_basics
export PYTHONPATH=.

mkdir -p logs checkpoints

# ==================================================
# 2. 定义学习率搜索范围
# ==================================================

LR_MAX_LIST=(1e-2 3e-2 1e-1 3e-1 1.0)
LR_MIN_LIST=(1e-3 3e-3 1e-2 3e-2 1e-1)

# ==================================================
# 3. 串行执行实验
# ==================================================

for i in "${!LR_MAX_LIST[@]}"; do

    LR_MAX="${LR_MAX_LIST[$i]}"
    LR_MIN="${LR_MIN_LIST[$i]}"

    EXP_NAME="lr-${LR_MAX}-327m"

    echo "=================================================="
    echo "Starting experiment: ${EXP_NAME}"
    echo "Peak LR: ${LR_MAX}"
    echo "Minimum LR: ${LR_MIN}"
    echo "Start time: $(date)"
    echo "=================================================="

    python -u run_training.py \
        --device cuda \
        --train-data data/tokenized_tinystories/tinystories_train.npy \
        --valid-data data/tokenized_tinystories/tinystories_valid.npy \
        --vocab-size 10000 \
        --context-length 256 \
        --num-layers 4 \
        --d-model 512 \
        --num-heads 16 \
        --d-ff 1344 \
        --rope-theta 10000 \
        --batch-size 32 \
        --max-iters 40000 \
        --lr-max "${LR_MAX}" \
        --lr-min "${LR_MIN}" \
        --beta1 0.9 \
        --beta2 0.999 \
        --eps 1e-8 \
        --weight-decay 0.01 \
        --max-grad-norm 1.0 \
        --warmup-iters 100 \
        --cosine-cycle-iters 40000 \
        --eval-interval 1000 \
        --eval-iters 20 \
        --log-interval 100 \
        --save-interval 5000 \
        --checkpoint "checkpoints/${EXP_NAME}.pt" \
        --seed 42 \
        --project CS336-A1 \
        --experiment-name "${EXP_NAME}" \
        --swanlab-mode cloud \
        2>&1 | tee "logs/${EXP_NAME}.log"

    echo "=================================================="
    echo "Completed experiment: ${EXP_NAME}"
    echo "End time: $(date)"
    echo "=================================================="

done

# ==================================================
# 4. 全部实验结束
# ==================================================

echo "All learning rate stability experiments completed."
echo "Finish time: $(date)"