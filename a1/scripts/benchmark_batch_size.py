"""
CS336 Assignment 1 — Batch Size Memory Benchmark (Stage 1)

本脚本用于测试不同 Batch Size 下 Transformer 语言模型的显存占用
和计算性能，确定 GPU 显存限制下的最大短程可行 Batch Size。

主要功能：
1. 采用指数搜索与二分搜索，快速确定显存上限对应的 Batch Size 区间。
2. 使用独立子进程执行各组短程训练，避免显存分配状态相互影响。
3. 统计峰值分配显存、峰值保留显存、平均单步耗时及吞吐量。
4. 捕获 CUDA OOM 异常，确定 Batch Size 的可行边界。

实验结果用于指导 Stage 2 的 Batch Size 正式训练实验。
短程测试成功不代表长程训练一定能够稳定运行。
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from einops import rearrange

from cs336_basics.nn import TransformerLM, cross_entropy
from cs336_basics.data import get_batch
from cs336_basics.optimizer import (
    AdamW,
    learning_rate_schedule,
    gradient_clipping,
)


# ==================================================
# 1. 实验配置
# ==================================================

DEVICE = "cuda"
SEED = 42

TRAIN_DATA_PATH = "data/tokenized_tinystories/tinystories_train.npy"

VOCAB_SIZE = 10000
CONTEXT_LENGTH = 256
NUM_LAYERS = 4
D_MODEL = 512
NUM_HEADS = 16
D_FF = 1344
ROPE_THETA = 10000

LR_MAX = 1e-3
LR_MIN = 1e-4

BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0

# 学习率预热步数
LR_WARMUP_ITERS = 10 # 学习率 Warmup：逐渐增大学习率，改善训练稳定性

# 性能测试预热步数
BENCHMARK_WARMUP_STEPS = 10 # 性能测量预热：排除 CUDA 初始化、Kernel 初始化等开销

# 正式性能测量步数
MEASUREMENT_STEPS = 50

TOTAL_STEPS = BENCHMARK_WARMUP_STEPS + MEASUREMENT_STEPS

# 搜索参数
INITIAL_BATCH_SIZE = 32
SEARCH_FACTOR = 2
SEARCH_TOLERANCE = 8

# 用于区分 CUDA OOM 与其他程序异常
OOM_EXIT_CODE = 42


# ==================================================
# 2. 测试单个 Batch Size
# ==================================================

def benchmark(batch_size: int) -> None:

    # 设置随机种子
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    # 加载训练数据
    train_data = np.load(
        TRAIN_DATA_PATH,
        mmap_mode="r",
        allow_pickle=False,
    )

    # 重置峰值显存统计
    torch.cuda.reset_peak_memory_stats()

    # 初始化模型
    model = TransformerLM(
        vocab_size=VOCAB_SIZE,
        context_length=CONTEXT_LENGTH,
        num_layers=NUM_LAYERS,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        d_ff=D_FF,
        rope_theta=ROPE_THETA,
        device=DEVICE,
    )

    # 初始化优化器
    optimizer = AdamW(
        model.parameters(),
        lr=LR_MAX,
        betas=(BETA1, BETA2),
        eps=EPS,
        weight_decay=WEIGHT_DECAY,
    )

    model.train()

    # 初始化计时变量
    start_time = None

    # ==================================================
    # 3. 执行短程训练
    # ==================================================

    for step in range(TOTAL_STEPS):

        current_iter = step + 1

        # 性能预热结束后，开始正式计时
        if step == BENCHMARK_WARMUP_STEPS:

            torch.cuda.synchronize()

            start_time = time.perf_counter()

        # 更新学习率
        lr = learning_rate_schedule(
            t=current_iter,
            alpha_max=LR_MAX,
            alpha_min=LR_MIN,
            T_w=LR_WARMUP_ITERS,
            T_c=TOTAL_STEPS,
        )

        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # 采样训练 Batch
        inputs, targets = get_batch(
            train_data,
            batch_size,
            CONTEXT_LENGTH,
            device=DEVICE,
        )

        # 清空梯度
        optimizer.zero_grad(set_to_none=True)

        # Forward
        logits = model(inputs)

        # 合并 Batch 和 Sequence 维度
        flat_logits = rearrange(
            logits,
            "batch seq vocab -> (batch seq) vocab",
        )

        flat_targets = rearrange(
            targets,
            "batch seq -> (batch seq)",
        )

        # 计算 Loss
        loss = cross_entropy(
            flat_logits,
            flat_targets,
        )

        # Backward
        loss.backward()

        # Gradient Clipping
        gradient_clipping(
            model.parameters(),
            MAX_GRAD_NORM,
        )

        # Optimizer Step
        optimizer.step()

    # ==================================================
    # 4. 统计性能指标
    # ==================================================

    torch.cuda.synchronize()

    assert start_time is not None, "Benchmark timer was not initialized."

    elapsed_time = time.perf_counter() - start_time

    # 峰值实际分配显存
    peak_allocated = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    # 峰值保留显存
    peak_reserved = (
        torch.cuda.max_memory_reserved() / 1024**3
    )

    # 正式测量阶段处理的 Token 数量
    total_tokens = (
        batch_size
        * CONTEXT_LENGTH
        * MEASUREMENT_STEPS
    )

    # 计算吞吐量
    throughput = total_tokens / elapsed_time

    # 平均单步耗时
    step_time_ms = (
        elapsed_time / MEASUREMENT_STEPS * 1000
    )

    # 输出结果
    print(
        f"Batch Size: {batch_size:4d} | "
        f"Peak Allocated: {peak_allocated:.2f} GiB | "
        f"Peak Reserved: {peak_reserved:.2f} GiB | "
        f"Step Time: {step_time_ms:.2f} ms | "
        f"Throughput: {throughput:.2f} tokens/s | "
        f"Status: SUCCESS",
        flush=True,
    )


# ==================================================
# 5. 使用独立进程测试 Batch Size
# ==================================================

def test_batch_size(batch_size: int) -> bool:

    print(
        f"\nTesting Batch Size = {batch_size}",
        flush=True,
    )

    # 当该进程结束后，它占用的 GPU 显存会被释放。这样下一组实验不受之前的 CUDA 显存分配状态影响
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--batch-size",
            str(batch_size),
        ]
    )

    # 正常退出
    if result.returncode == 0:
        return True

    # CUDA OOM
    if result.returncode == OOM_EXIT_CODE:
        return False

    # 其他异常不能被误判为 OOM
    raise RuntimeError(
        f"Benchmark failed unexpectedly at "
        f"Batch Size = {batch_size}, "
        f"exit code = {result.returncode}"
    )


# ==================================================
# 6. 指数搜索 + 二分搜索
# ==================================================

def search_max_batch_size() -> None:

    print("=" * 70)
    print("Stage 1: Batch Size Memory Limit Test")
    print("=" * 70)

    # --------------------------------------------------
    # 6.1 指数搜索
    # --------------------------------------------------

    print("\nExponential Search")

    batch_size = INITIAL_BATCH_SIZE
    low = None

    while test_batch_size(batch_size):

        low = batch_size

        batch_size *= SEARCH_FACTOR

    # 第一个发生 OOM 的 Batch Size
    high = batch_size

    if low is None:
        raise RuntimeError(
            "Initial Batch Size = 32 failed. "
            "Check available GPU memory."
        )

    print(f"\nLast successful Batch Size: {low}")
    print(f"First OOM Batch Size: {high}")

    # --------------------------------------------------
    # 6.2 二分搜索
    # --------------------------------------------------

    print("\nBinary Search")

    while high - low > SEARCH_TOLERANCE:

        mid = (low + high) // 2

        if test_batch_size(mid):

            low = mid

        else:

            high = mid

    # --------------------------------------------------
    # 6.3 输出最终结果
    # --------------------------------------------------

    print("\n" + "=" * 70)

    print(f"Maximum tested feasible Batch Size: {low}")

    print(f"Known OOM Batch Size: {high}")

    print(f"Search interval width: {high - low}")

    print("=" * 70)


# ==================================================
# 7. 程序入口
# ==================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    # 未指定 Batch Size：执行自动搜索
    if args.batch_size is None:

        search_max_batch_size()

    # 指定 Batch Size：测试单个实验组
    else:

        try:

            benchmark(args.batch_size)

        except torch.cuda.OutOfMemoryError:

            print(
                f"Batch Size: {args.batch_size:4d} | "
                f"Status: OOM",
                flush=True,
            )

            sys.exit(OOM_EXIT_CODE)