#!/usr/bin/env bash
set -euo pipefail

# 1. Python 模块搜索路径
export PYTHONPATH=.

# 2. 创建输出目录
mkdir -p logs checkpoints

# 3. 运行 Batch Size = 224 实验
python -u scripts/run_training_batch_size.py \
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
    --batch-size 224 \
    --eval-batch-size 32 \
    --max-iters 5714 \
    --lr-max 1e-3 \
    --lr-min 1e-4 \
    --beta1 0.9 \
    --beta2 0.999 \
    --eps 1e-8 \
    --weight-decay 0.01 \
    --max-grad-norm 1.0 \
    --warmup-iters 14 \
    --cosine-cycle-iters 5714 \
    --eval-interval 143 \
    --eval-iters 20 \
    --log-interval 14 \
    --save-interval 714 \
    --checkpoint checkpoints/bs-224-327m.pt \
    --seed 42 \
    --project CS336-A1 \
    --experiment-name bs-224-327m \
    --swanlab-mode cloud \
    2>&1 | tee logs/bs-224-327m.log