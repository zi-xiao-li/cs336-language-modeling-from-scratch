import os
import numpy as np
import torch

from torch import Tensor
from jaxtyping import Integer, Int
from typing import BinaryIO, IO

def get_batch(
        dataset: Integer[np.ndarray, "num_tokens"], # 包含 token id 的整数数组
        batch_size: int,
        context_length: int,
        device: str,
) -> tuple[
    Int[Tensor, "batch_size context_length"],
    Int[Tensor, "batch_size context_length"],
]:

    # 1. 检查数据长度
    if len(dataset) <= context_length:
        raise ValueError(
            "Dataset must contain more tokens than context_length."
        )

    # 2.随机采样 batch_size 个起始索引
    start_indices : Int[np.ndarray, "batch_size"] = np.random.randint( # randint 的采样范围为左闭右开区间 [low, high)
        low=0,
        high=len(dataset) - context_length,
        size=batch_size,
    )

    # 3. 构造输入序列（Input Sequences）
    inputs: Integer[np.ndarray, "batch_size context_length"] = np.stack(  # Integer: 兼容 uint16
        [
            dataset[i: i + context_length] 
            for i in start_indices
        ],
        axis=0, # 沿着第 0 个维度（也就是“行”的方向）把数据“叠”起来
    )

    # 4. 构造目标序列（Next-token Targets）
    targets: Integer[np.ndarray, "batch_size context_length"] = np.stack(
        [
            dataset[i + 1: i + context_length + 1]
            for i in start_indices
        ],
        axis=0,
    )

    # 5. 将 NumPy 数组转换为 PyTorch Tensor
    # 原始数据集为 uint16，需要转换成 int64（torch.long）
    # int64 是 Embedding 和索引操作常用的 Token ID 数据类型
    # 只转换当前采样的 Batch，不转换整个数据集
    input_tensor: Int[Tensor, "batch_size context_length"] = (
        torch.from_numpy(inputs.astype(np.int64))
    )

    target_tensor: Int[Tensor, "batch_size context_length"] = (
        torch.from_numpy(targets.astype(np.int64))
    )

    # 6. 将输入和目标 Tensor 移动到指定设备
    input_tensor = input_tensor.to(device)
    target_tensor = target_tensor.to(device)

    
    return input_tensor, target_tensor


def save_checkpoint(
        model: torch.nn.Module, # nn.Module 既可以表示整个模型，也可以表示模型中的一个子模块
        optimizer: torch.optim.Optimizer,
        iteration: int,  # 迭代到当前的步数
        out: str | os.PathLike | BinaryIO | IO[bytes], # 字符串（路径）, 路径对象, 打开的文件（文本或二进制）
) -> None:

    # 1. 构造 Checkpoint 字典
     # 将恢复训练所需要的三类状态保存在同一个字典中
    checkpoint = {

        # 1.1 获取模型的状态字典
        # 包含模型的所有可学习参数以及持久化 Buffer
        "model_state_dict": model.state_dict(),

        # 1.2 获取优化器的状态字典
        # 对于 AdamW，包括 m、v、t 以及参数组的超参数
        "optimizer_state_dict": optimizer.state_dict(),

        # 1.3 保存当前训练迭代步数
        # 用于恢复训练进度和学习率调度
        "iteration": iteration,

    }

    # 2. 将 Checkpoint 字典序列化并保存
    torch.save(checkpoint, out)


def load_checkpoint(
        src: str | os.PathLike | BinaryIO | IO[bytes],
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
) -> int:

    # 1. 从文件中加载 Checkpoint 字典
    checkpoint = torch.load(
        src,
        map_location="cpu",
    )

    # 2. 恢复模型状态
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # 3. 恢复优化器状态
    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    # 4. 获取保存的训练迭代步数
    iteration: int = checkpoint["iteration"]

    # 5. 返回迭代步数，供训练循环确定恢复位置
    return iteration # Learning Rate Scheduler 依赖当前训练步数，如果不返回而是从 0 开始，就会重新 warm up


    

    