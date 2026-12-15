# 一个独立实验脚本

import math
import torch

from collections.abc import Callable
from typing import Optional


class SGD(torch.optim.Optimizer):

    def __init__(self, params, lr=1e-3): 

        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")

        defaults = {"lr": lr}
        super().__init__(params, defaults)

    # 参数更新方法 step()
    def step(self, closure: Optional[Callable] = None): # closure 是一个可选的函数，用于重新计算 Loss

        loss = None if closure is None else closure()

        for group in self.param_groups: # 遍历参数组, 参数组允许我们对模型的不同部分设置不同的超参数，比如 params: lr

            lr = group["lr"]

            for p in group["params"]: # 遍历每个参数张量

                if p.grad is None:
                    continue

                state = self.state[p] # PyTorch 优化器可以为每个参数保存一个独立的状态字典
                t = state.get("t", 0)
                grad = p.grad.data

                # 更新参数
                p.data -= lr / math.sqrt(t + 1) * grad

                # 更新迭代次数
                state["t"] = t + 1

        return loss


# 1. 固定随机种子，保证实验可复现
torch.manual_seed(42)

# 2. 初始化权重
initial_weights = 5 * torch.randn(10, 10)

# 3. 设置实验学习率
learning_rates = [1e1, 1e2, 1e3]

# 4. 分别测试三个学习率
for lr in learning_rates:

    # 4.1 使用相同的初始权重
    weights = torch.nn.Parameter(initial_weights.clone())

    # 4.2 初始化优化器
    opt = SGD([weights], lr=lr)

    print(f"\nLearning Rate: {lr}")

    # 4.3 训练 10 次迭代
    for t in range(10):

        # 清空梯度
        opt.zero_grad()

        # 计算损失
        loss = (weights ** 2).mean()

        # 打印损失
        print(f"Step {t}: Loss = {loss.item():.6e}")

        # 反向传播
        loss.backward()

        # 更新参数
        opt.step()
