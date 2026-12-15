"""
Batch Size 专项实验

CS336 Assignment 1 — Batch Size Experiment (Stage 2)

本脚本基于 run_training.py，用于研究不同 Batch Size
对 Transformer 语言模型训练效率和收敛效果的影响。

主要修改：
1. 将训练与评估的 Batch Size 解耦，统一评估条件。
2. 记录累计训练 Token 数量，便于在相同 Token 预算下比较模型表现。
3. 通过 SwanLab 绘制基于 Step、Time 和 Training Tokens 的学习曲线。

保留原有模型架构、优化器及训练逻辑，通过命令行参数控制实验配置。
"""

import time
import math
import swanlab

import argparse
from pathlib import Path

import numpy as np
import torch

from torch import Tensor
from jaxtyping import Float, Int, Integer
from einops import rearrange

from cs336_basics.nn import TransformerLM, cross_entropy

from cs336_basics.data import (
    get_batch,
    save_checkpoint,
    load_checkpoint,
)

from cs336_basics.optimizer import (
    AdamW,
    learning_rate_schedule,
    gradient_clipping,
)


# ==================================================
# 1. 评估函数 (Evaluation Function)
# ==================================================

"""
定期计算模型在训练集 (Train Dataset) 和验证集 (Validation Dataset) 上的平均 Loss
用来判断模型的训练效果以及是否出现过拟合
"""

@torch.no_grad()
def estimate_loss(
    model: TransformerLM,
    train_data: Integer[np.ndarray, "num_train_tokens"],
    valid_data: Integer[np.ndarray, "num_valid_tokens"],
    batch_size: int,
    context_length: int,
    vocab_size: int,
    eval_iters: int,
    device: str,
) -> dict[str, float]: # 返回一个字典，键是 str, 值是 float
    """
    分别计算训练集和验证集上的平均 Loss。

    Args:
        model: Transformer Language Model.
        train_data: 训练集 Token IDs.
        valid_data: 验证集 Token IDs.
        batch_size: 每个 Batch 的序列数量.
        context_length: 每条序列的长度.
        vocab_size: 词表大小.
        eval_iters: 每个数据集的评估迭代次数.
        device: 计算设备.

    Returns:
        包含 Train Loss 和 Validation Loss 的字典.
    """

    if eval_iters <= 0:
        raise ValueError("eval_iters must be positive.")

    # 记录模型原来的模式
    was_training: bool = model.training # 在修改模型状态之前，先记下模型当前是处于‘训练模式’还是‘评估模式’

    # 切换到评估模式
    # 训练模式和评估模式决定了模型内部的一些特殊层（如 Dropout 和 BatchNorm）的行为
    model.eval() 

    # 保存评估结果
    results: dict[str, float] = {}

    # 依次评估训练集和验证集
    datasets = {
        "train": train_data,
        "valid": valid_data,
    }

    for name, dataset in datasets.items():

        # 保存每个 batch 的 loss
        losses: list[float] = []

        for _ in range(eval_iters):

            # --------------------------------------------------
            # 1. 采样 Batch
            # --------------------------------------------------

            inputs: Int[Tensor, "batch_size context_length"]
            targets: Int[Tensor, "batch_size context_length"]

            inputs, targets = get_batch(
                dataset,
                batch_size=batch_size,
                context_length=context_length,
                device=device,
            )

            # --------------------------------------------------
            # 2. Forward Pass
            # --------------------------------------------------

            logits: Float[
                Tensor, "batch_size context_length vocab_size"
            ] = model(inputs)

            # --------------------------------------------------
            # 3. 合并 Batch 和 Sequence 维度
            # --------------------------------------------------
            
            flat_logits: Float[
                Tensor, "num_tokens vocab_size"
            ] = rearrange(
                logits,
                "batch seq vocab -> (batch seq) vocab",
            )

            flat_targets: Int[
                Tensor,  "num_tokens"
            ] = rearrange(
                targets,
                "batch seq -> (batch seq)",
            )

            # --------------------------------------------------
            # 4. Cross Entropy
            # --------------------------------------------------

            loss: Float[Tensor, ""] = cross_entropy(
                flat_logits,
                flat_targets,
            )

            # 保存当前 Batch 的 Loss
            losses.append(loss.item())

        # 计算当前数据集的平均 Loss
        results[name] = sum(losses) / len(losses)

    # 恢复模型原来的模式
    model.train(was_training)

    return results


# ==================================================
# 2. 参数配置 (Parse Arguments)
# ==================================================

def parse_args() -> argparse.Namespace: # 把在命令行输入的参数变成它的属性

    # 实例化一个“解析器”对象
    parser = argparse.ArgumentParser( # argparse: 命令行参数解析标准库
        description="Train a Transformer Language Model."
    )

    # --------------------------------------------------
    # 2.1 数据配置
    # --------------------------------------------------

    parser.add_argument(
        "--train-data",
        type=str,
        default="data/tokenized_tinystories/tinystories_train.npy",
    )

    parser.add_argument(
        "--valid-data",
        type=str,
        default="data/tokenized_tinystories/tinystories_valid.npy",
    )

    # --------------------------------------------------
    # 2.2 模型配置
    # --------------------------------------------------

    parser.add_argument(
        "--vocab-size",
        type=int,
        default=10000,
    )

    parser.add_argument(
        "--context-length",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--num-layers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--d-model",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--num-heads",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--d-ff",
        type=int,
        default=1344,
    )

    parser.add_argument(
        "--rope-theta",
        type=float,
        default=10000.0,
    )

    # --------------------------------------------------
    # 2.3 Training 配置
    # --------------------------------------------------

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--max-iters",
        type=int,
        default=5000,
    )

    # --------------------------------------------------
    # 2.4 AdamW 配置
    # --------------------------------------------------

    parser.add_argument(
        "--lr-max",
        type=float,
        default=3e-4,
    )

    parser.add_argument(
        "--lr-min",
        type=float,
        default=3e-5,
    )

    parser.add_argument(
        "--beta1",
        type=float,
        default=0.9,
    )

    parser.add_argument(
        "--beta2",
        type=float,
        default=0.999,
    )

    parser.add_argument(
        "--eps",
        type=float,
        default=1e-8,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
    )

    # --------------------------------------------------
    # 2.5 Gradient Clipping 配置
    # --------------------------------------------------

    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
    )

    # --------------------------------------------------
    # 2.6 Learning Rate Schedule 配置
    # --------------------------------------------------

    parser.add_argument(
        "--warmup-iters",  # 预热步数
        type=int,
        default=100,
    )

    parser.add_argument(
        "--cosine-cycle-iters", # 余弦退火结束步数
        type=int,
        default=None,
    )

    # --------------------------------------------------
    # 2.7 Evaluation 和 Logging 配置
    # --------------------------------------------------

    parser.add_argument(
        "--eval-interval",
        type=int,
        default=100, # 每训练 100 次迭代，进行一次模型评估; 这里的评估通常包括 Training Loss 和 Validation Loss
    )

    parser.add_argument(
        "--eval-iters",
        type=int,
        default=10, # 每次评估时，分别从训练集和验证集采样 10 个 Batch
    )

    # Stage 2: 统一不同训练 Batch Size 的评估 Batch Size
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--log-interval",
        type=int,
        default=10, # 每训练 10 次迭代，输出一次训练日志
    )

    # --------------------------------------------------
    # 2.8 Checkpoint 配置
    # --------------------------------------------------

    parser.add_argument(
        "--save-interval",
        type=int,
        default=500, # 每训练 500 次 Iteration，保存一次 Checkpoint
    )

    parser.add_argument(
        "--checkpoint", # 指定 Checkpoint 文件的保存位置
        type=str,
        default="checkpoints/tinystories.pt",
    )

    parser.add_argument(
        "--resume", # 该参数决定训练开始时，是从头训练还是恢复之前的训练
        type=str,
        default=None,
    )

    # --------------------------------------------------
    # 2.9 其他配置
    # --------------------------------------------------

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
    )

    # --------------------------------------------------
    # 2.10 SwanLab 实验跟踪配置
    # --------------------------------------------------

    parser.add_argument(
        "--project",
        type=str,
        default="CS336-A1",
    )

    parser.add_argument(
        "--experiment-name",
        type=str,
        default="tinystories-baseline",
    )

    parser.add_argument(
        "--swanlab-mode",
        type=str,
        choices=["cloud", "local", "offline", "disabled"],
        default="cloud",
    )


    args = parser.parse_args()

    # 学习率调度策略的补充：
    # 默认将 Cosine Cycle 设置为最大训练步数
    # 这是官方明确建议的设置：
    # 当使用 N 个训练步数时，建议调整余弦学习率衰减计划，使其恰好在第 N 步结束衰减（即达到最小学习率）
    if args.cosine_cycle_iters is None:
        args.cosine_cycle_iters = args.max_iters

    return args


# ==================================================
# 3. 主训练函数 (Main Training Function)
# ==================================================

def main() -> None:

    args = parse_args()

    # --------------------------------------------------
    # 3.1 检查参数合法性
    # --------------------------------------------------

    if args.vocab_size <= 0:
        raise ValueError("vocab_size must be positive.")

    if args.context_length <= 0:
        raise ValueError("context_length must be positive.")

    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if args.eval_batch_size <= 0:
        raise ValueError("eval_batch_size must be positive.")

    if args.max_iters <= 0:
        raise ValueError("max_iters must be positive.")

    if args.num_layers <= 0 or args.d_model <= 0:
        raise ValueError("Model dimensions must be positive.")

    if args.num_heads <= 0:
        raise ValueError("num_heads must be positive.")

    if args.d_model % args.num_heads != 0:
        raise ValueError("d_model must be divisible by num_heads.")

    if args.d_ff <= 0 or args.rope_theta <= 0:
        raise ValueError("d_ff and rope_theta must be positive.")

    if args.lr_max < 0 or args.lr_min < 0:
        raise ValueError("Learning rates cannot be negative.")

    if args.lr_min > args.lr_max:
        raise ValueError("lr_min cannot exceed lr_max.")

    if not 0 <= args.warmup_iters < args.cosine_cycle_iters:
        raise ValueError(
            "Require 0 <= warmup_iters < cosine_cycle_iters."
        )

    if args.weight_decay < 0 or args.eps < 0:
        raise ValueError("weight_decay and eps cannot be negative.")

    if not 0 <= args.beta1 < 1:
        raise ValueError("beta1 must be in [0, 1).")

    if not 0 <= args.beta2 < 1:
        raise ValueError("beta2 must be in [0, 1).")

    if args.max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive.")

    if min(
        args.eval_interval,
        args.eval_iters,
        args.log_interval,
    ) <= 0:
        raise ValueError(
            "Evaluation and logging intervals must be positive."
        )

    if args.save_interval < 0:
        raise ValueError("save_interval cannot be negative.")

    # --------------------------------------------------
    # 3.2 设置随机种子
    # --------------------------------------------------

    # NumPy 和 PyTorch 的随机数生成器
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # --------------------------------------------------
    # 3.3 选择计算设备
    # --------------------------------------------------

    if args.device == "auto":

        device: str = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    else:
        device = args.device

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if device.startswith("mps") and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available.")

    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)

    print(f"Training device: {device}")

    # --------------------------------------------------
    # 3.4 加载训练集和验证集
    # --------------------------------------------------

    # 使用 Memory Mapping，避免一次性将整个数据集加载到 RAM
    train_data: Integer[
        np.ndarray, "num_train_tokens"
    ] = np.load(
        args.train_data,
        mmap_mode="r",
        allow_pickle=False,
    )

    valid_data: Integer[
        np.ndarray, "num_valid_tokens"
    ] = np.load(
        args.valid_data,
        mmap_mode="r",
        allow_pickle=False,
    )

    print(f"Train dataset shape: {train_data.shape}")
    print(f"Validation dataset shape: {valid_data.shape}")

    # 检查数据长度
    if len(train_data) <= args.context_length:
        raise ValueError("Training dataset is too short.")

    if len(valid_data) <= args.context_length:
            raise ValueError("Validation dataset is too short.")

    # --------------------------------------------------
    # 3.5 初始化 TransformerLM
    # --------------------------------------------------

    model: TransformerLM = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        num_layers=args.num_layers,
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        device=device,
    )

    # 统计模型参数量
    """
    为什么要统计模型参数量？
    1) 衡量模型规模：例如 7B、14B、70B 模型中的 B 就代表 Billion Parameters (十亿参数)
    2) 估算模型权重显存：例如 FP32 每个参数占 4 bytes, 1B 参数理论上需要约 4 GB 权重存储空间
    3) 分析模型架构：比较 Embedding、Attention、FFN、LM Head 等组件分别占多少参数
    """
    num_parameters: int = sum(
        # # model.parameters(): 获取整个模型中所有的参数张量（Parameter Tensors）
        # p.numel(): 计算一个张量包含多少个元素
        p.numel() for p in model.parameters() 
    )

    print(f"Model parameters: {num_parameters:,}") 

    # --------------------------------------------------
    # 3.6 初始化 AdamW
    # --------------------------------------------------

    optimizer: AdamW = AdamW(
        model.parameters(),
        lr=args.lr_max, # AdamW 初始化时的默认学习率，后续会被 Cosine Learning Rate Schedule 动态覆盖
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )

    # --------------------------------------------------
    # 3.7 恢复 Checkpoint（如果指定）
    # --------------------------------------------------

    start_iter: int = 0

    if args.resume is not None:

        start_iter = load_checkpoint(
            src=args.resume,
            model=model,
            optimizer=optimizer,
        )

        print(f"Resuming from iteration {start_iter}")

    if start_iter < 0:
        raise ValueError("Checkpoint iteration cannot be negative.")

    if start_iter > args.max_iters:
        raise ValueError(
            "Checkpoint iteration exceeds max_iters."
        )

    # --------------------------------------------------
    # 3.8 创建 Checkpoint 保存目录
    # --------------------------------------------------

    checkpoint_path = Path(args.checkpoint)

    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------
    # 3.9 初始化 SwanLab
    # --------------------------------------------------

    swanlab.init(
        project=args.project,
        experiment_name=args.experiment_name,
        mode=args.swanlab_mode,
        # 将原有超参数展开，再添加实际运行信息
        config={ 
            **vars(args),
            "actual_device": device,
            "num_parameters": num_parameters,
            "num_train_tokens": len(train_data),
            "num_valid_tokens": len(valid_data),
            "start_iter": start_iter,
            "tokens_per_batch": (
                args.batch_size * args.context_length
            ),
        },
    )

    # 定义以实际经过时间为横轴的 Loss 曲线
    swanlab.define_metric(
        "time/train_loss", # 当前训练 Batch 的 Loss
        x_axis="time/train_seconds",
    )

    swanlab.define_metric(
        "time/eval_train_loss", # 训练集多个随机 Batch 的平均 Loss
        x_axis="time/eval_seconds",
    )

    swanlab.define_metric(
        "time/valid_loss", # 验证集多个随机 Batch 的平均 Loss
        x_axis="time/eval_seconds",
    )

    # Stage 2: 以累计训练 Token 数量为横轴，比较不同 Batch Size 的学习曲线
    swanlab.define_metric(
        "tokens/train_loss",
        x_axis="tokens/train_seen",
    )

    swanlab.define_metric(
        "tokens/eval_train_loss",
        x_axis="tokens/eval_seen",
    )

    swanlab.define_metric(
        "tokens/valid_loss",
        x_axis="tokens/eval_seen",
    )

    # 记录训练循环开始时间
    start_time: float = time.perf_counter()

    # ==================================================
    # 4. Training Loop
    # ==================================================

    model.train()

    for step in range(start_iter, args.max_iters):

        # 当前已经完成的训练步数
        current_iter: int = step + 1

        # 当前累计处理的训练 Token 数量
        tokens_seen: int = (
            current_iter * args.batch_size * args.context_length
        )

        # --------------------------------------------------
        # 4.1 更新 Learning Rate
        # --------------------------------------------------

        lr: float = learning_rate_schedule(
            t=current_iter,
            alpha_max=args.lr_max,
            alpha_min=args.lr_min,
            T_w=args.warmup_iters,
            T_c=args.cosine_cycle_iters,
        )

        # 更新每个参数组的学习率
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # --------------------------------------------------
        # 4.2 采样 Training Batch
        # --------------------------------------------------

        inputs: Int[ 
            Tensor, "batch_size context_length"
        ]

        targets: Int[
            Tensor, "batch_size context_length"
        ]

        inputs, targets = get_batch(  
            train_data,
            args.batch_size,
            args.context_length,
            device=device,
        )

        # --------------------------------------------------
        # 4.3 清空之前的梯度
        # --------------------------------------------------

        optimizer.zero_grad(set_to_none=True) # 直接把整个梯度张量从内存里删掉

        # --------------------------------------------------
        # 4.4 Forward Pass
        # --------------------------------------------------

        logits: Float[
            Tensor, "batch_size context_length vocab_size"
        ] = model(inputs)

        # --------------------------------------------------
        # 4.5 合并 Batch 和 Sequence 维度
        # --------------------------------------------------

        flat_logits: Float[
            Tensor, "num_tokens vocab_size"
        ] = rearrange(
            logits,
            "batch seq vocab -> (batch seq) vocab",
        )

        flat_targets: Int[
            Tensor, "num_tokens"
        ] = rearrange(
            targets,
            "batch seq -> (batch seq)",
        )

        # --------------------------------------------------
        # 4.6 计算 Cross Entropy Loss
        # --------------------------------------------------

        loss: Float[Tensor, ""] = cross_entropy(
            flat_logits,
            flat_targets,
        )

        # --------------------------------------------------
        # 4.7 Backward Pass
        # --------------------------------------------------

        loss.backward()

        # --------------------------------------------------
        # 4.8 Gradient Clipping
        # --------------------------------------------------

        gradient_clipping(
            model.parameters(),
            args.max_grad_norm,
        )

        # --------------------------------------------------
        # 4.9 更新模型参数
        # --------------------------------------------------

        optimizer.step()

        # --------------------------------------------------
        # 4.10 记录 Training Loss
        # --------------------------------------------------

        if (
            current_iter % args.log_interval == 0
            or current_iter == args.max_iters
        ):

            # 将当前 Batch Loss 转换为 Python float
            train_loss: float = loss.item()

            # 如果使用 GPU，等待 CUDA 运算完成后再记录时间
            if device.startswith("cuda"):
                torch.cuda.synchronize(device=device)

            # 计算训练开始后实际经过的时间
            elapsed_time: float = (
                time.perf_counter() - start_time
            )

            # 输出终端日志
            print(
                f"Iter {current_iter:6d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"LR: {lr:.6e} | "
                f"Time: {elapsed_time:.2f}s",
                flush=True,
            )

            # 将训练指标记录至 SwanLab
            swanlab.log(
                {
                    "train/loss": train_loss, # 当前 Batch 的 Loss，对应的横轴是 Step
                    "train/learning_rate": lr, # 当前学习率

                    "time/train_seconds": elapsed_time, # 从训练开始到现在经过的时间
                    "time/train_loss": train_loss, # 用于绘制时间维度曲线的 Loss，对应的横轴是 Time

                    "tokens/train_seen": tokens_seen,
                    "tokens/train_loss": train_loss,
                },
                step=current_iter, # 上述所有指标都属于第 current_iter 次训练迭代
            )

        # --------------------------------------------------
        # 4.11 定期评估模型
        # --------------------------------------------------

        if (
            current_iter % args.eval_interval == 0
            or current_iter == args.max_iters
        ):

            # 评估训练集和验证集
            losses: dict[str, float] = estimate_loss(
                model=model,
                train_data=train_data,
                valid_data=valid_data,
                batch_size=args.eval_batch_size,
                context_length=args.context_length,
                vocab_size=args.vocab_size,
                eval_iters=args.eval_iters,
                device=device,
            )

            # 提取评估结果
            eval_train_loss: float = losses["train"]
            valid_loss: float = losses["valid"]

            # 计算验证集困惑度
            perplexity: float = math.exp(valid_loss)

            # 如果使用 GPU，等待 CUDA 运算完成
            if device.startswith("cuda"):
                torch.cuda.synchronize(device=device)

            # 计算实际经过的时间
            eval_elapsed_time: float = (
                time.perf_counter() - start_time
            )

            # 输出终端日志
            print(
                f"[Evaluation] Iter {current_iter} | "
                f"Train Loss: {eval_train_loss:.4f} | "
                f"Valid Loss: {valid_loss:.4f} | "
                f"Perplexity: {perplexity:.4f} | "
                f"Time: {eval_elapsed_time:.2f}s",
                flush=True,
            )

            # 将评估指标记录至 SwanLab
            swanlab.log(
                {
                    "eval/train_loss": eval_train_loss,
                    "eval/valid_loss": valid_loss,
                    "eval/perplexity": perplexity,

                    "time/eval_seconds": eval_elapsed_time,
                    "time/eval_train_loss": eval_train_loss,
                    "time/valid_loss": valid_loss,

                    "tokens/eval_seen": tokens_seen,
                    "tokens/eval_train_loss": eval_train_loss,
                    "tokens/valid_loss": valid_loss,
                },
                step=current_iter,
            )

        # --------------------------------------------------
        # 4.12 定期保存 Checkpoint
        # --------------------------------------------------

        if (
            args.save_interval > 0
            and current_iter % args.save_interval == 0
        ):

            save_checkpoint(
                model,
                optimizer,
                current_iter,
                checkpoint_path,
            )

            print(
                f"Checkpoint saved at iteration {current_iter}"
            )

    # ==================================================
    # 5. 保存最终 Checkpoint
    # ==================================================

    save_checkpoint(
        model,
        optimizer,
        args.max_iters,
        checkpoint_path,
    )

    print("\nTraining completed.")

    print(f"Final checkpoint: {checkpoint_path}")

    # --------------------------------------------------
    # 5.1 结束 SwanLab 实验
    # --------------------------------------------------

    swanlab.finish()

# ==================================================
# 6. Program Entry
# ==================================================

if __name__ == "__main__":
    main()

