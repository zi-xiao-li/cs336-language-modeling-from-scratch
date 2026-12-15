import math
import torch

from torch import Tensor
from jaxtyping import Float
from collections.abc import Callable, Iterable
from einops import einsum


class AdamW(torch.optim.Optimizer):

    def __init__(
            self,
            # params: 需要优化的模型参数（权重）
            params:Iterable[torch.nn.Parameter] | Iterable[dict], # Iterable: 可迭代对象，包括生成器（Generator）或包含字典的列表 [dict] 等
            lr: float = 1e-3, # 学习率（步长），初始学习率 0.001
            betas: tuple[float, float] = (0.9, 0.999), # 动量与平滑参数，分别控制一阶矩估计和二阶矩估计
            eps: float = 1e-8,
            weight_decay: float = 0.01, # 解耦权重衰减系数，用于正则化，抑制过拟合
    ):

        # 1. 检查超参数的合法性
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")

        if not 0 <= betas[0] < 1:
            raise ValueError(f"Invalid beta1: {betas[0]}")

        if not 0 <= betas[1] < 1:
            raise ValueError(f"Invalid beta2: {betas[1]}")

        if eps < 0:
            raise ValueError(f"Invalid epsilon: {eps}")

        if weight_decay < 0:
            raise ValueError(f"Invalid weight decay: {weight_decay}")

        # 2. 保存默认超参数
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }

        # 3. 初始化 Optimizer 父类
        super().__init__(params, defaults)


    # 关闭 step() 执行期间的梯度追踪，因为参数更新本身不需要构建计算图
    @torch.no_grad()
    def step(
        self,
        # closure 是一个可选函数，不接收参数，返回标量 Loss Tensor
        closure: Callable[[], Float[Tensor, ""]] | None=None, 
    ) -> Float[Tensor, ""] | None:

        # 1. 可选的 Loss 重新计算
        loss = None

        # 如果传入了 closure，则调用该函数重新计算 Loss
        if closure is not None:
            # 临时开启梯度追踪，以支持前向传播和反向传播
            with torch.enable_grad():
                loss = closure()


        """
        同一个 Group 里的参数，拥有同样的超参数（比如同样的学习率、同样的权重衰减）
        而比如第一个 Group, 其 group["params"] 里面可能装的是：[W1, W2], 即这个列表里有两个 p
        """
        # 2. 遍历参数组，获取超参数
        # self.param_groups 是 Optimizer 父类提供的列表
        # 每个元素是一个字典，存储一组模型参数及其对应的超参数
        # 例：第 1 层的 W_Q（整个矩阵）用 1e-5 的学习率；第 12 层的 W_Q（整个矩阵）用 1e-3 的学习率
        for group in self.param_groups:

            lr = group["lr"]               # 基础学习率 α
            beta1, beta2 = group["betas"]  # 一阶矩和二阶矩的衰减系数
            eps = group["eps"]             # 数值稳定性常数 ε
            weight_decay = group["weight_decay"]  # 权重衰减系数 λ

            # 3. 遍历每个参数张量
            # p 是一个完整的参数张量，例如 Transformer 中的 W_Q
            for p in group["params"]:

                # 如果当前参数没有梯度，则跳过该参数
                if p.grad is None:
                    continue
                
                # 获取 loss.backward() 计算出的当前梯度
                # grad 与参数 p 具有相同的形状
                grad: Float[Tensor, "..."] = p.grad

                # 3.1 初始化优化器状态
                # self.state 是 Optimizer 父类提供的状态字典
                # 每个参数 p 都对应一个独立的状态字典
                state = self.state[p]

                # 如果状态字典为空，说明该参数的优化器状态尚未初始化
                # 只在第一次处理该参数时初始化，避免丢失历史梯度信息
                if len(state) == 0:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)

                # 3.2 获取当前更新次数和历史矩估计
                state["t"] += 1

                t: int = state["t"]
                m: Float[Tensor, "..."] = state["m"]
                v: Float[Tensor, "..."] = state["v"]

                # 3.3 计算偏差修正后的学习率
                lr_t = (
                    lr * math.sqrt(1 - beta2 ** t)
                    / (1 - beta1 ** t)
                )

                # 3.4 应用解耦权重衰减
                p -= lr * weight_decay * p

                # 3.5 更新一阶矩估计
                m = beta1 * m + (1 - beta1) * grad

                # 3.6 更新二阶矩估计
                v = beta2 * v + (1 - beta2) * grad.pow(2)

                # 3.7 执行自适应参数更新
                p -= lr_t * m / (torch.sqrt(v) + eps)

                # 3.8 保存优化器状态
                state["m"] = m  # 更新一阶动量（历史梯度的平滑）
                state["v"] = v  # 更新二阶动量（历史梯度平方的平滑）

        return loss


def learning_rate_schedule(
        t: int, # 当前迭代步数
        alpha_max: float, # 最大学习率
        alpha_min: float, # 最小（最终）学习率
        T_w: int, # 预热结束步数
        T_c: int, # 余弦退火结束步数
) -> float: # 学习率

    # 1. Warm-up：预热阶段
    if t < T_w:
        return t / T_w * alpha_max

    # 2. Cosine Annealing：余弦退火阶段
    elif T_w <= t <= T_c:

        # 计算过程
        progress = (t - T_w) / (T_c - T_w)
        angle = progress * math.pi
        cosine_decay = 0.5 * (1 + math.cos(angle))

        lr = alpha_min + cosine_decay * (alpha_max - alpha_min)

        return lr

    # 3. Post-annealing：退火后阶段
    else:
        return alpha_min


@torch.no_grad()
def gradient_clipping(
    parameters: Iterable[torch.nn.Parameter],
    max_l2_norm: float,
) -> None: # 因为是原地修改

    # 1. 收集所有存在梯度的参数
    params = [
        p for p in parameters
        if p.grad is not None
    ]

    # 如果没有任何参数存在梯度，则直接结束函数
    if not params:
        return

    # 2. 设置数值稳定性常数
    eps = 1e-6

    # 3. 初始化所有梯度元素的平方和
    total_squared_norm: Float[Tensor, ""] = torch.zeros( # 标量 Tensor
        (),
        device=params[0].device,
        dtype=torch.float32,
    )

    # 4. 遍历每个参数张量，累计梯度平方和
    for p in params:

        # 确认当前参数的梯度不为 None
        # 帮助 Pylance 将类型从 Tensor | None 缩窄为 Tensor
        assert p.grad is not None

        grad: Float[Tensor, "..."] = p.grad

        # 转换为 FP32 后计算范数，提高数值稳定性
        grad_fp32 = grad.float()

        # 对所有梯度元素进行平方，然后求和
        squared_norm: Float[Tensor, ""] = einsum(
            grad_fp32,
            grad_fp32,
            "..., ... ->", # 输出为标量
        )

        # 累加当前参数张量的梯度平方和
        total_squared_norm += squared_norm

    # 5. 对总平方和开根号，得到全局 L2 范数
    total_norm: Float[Tensor, ""] = torch.sqrt(
        total_squared_norm
    )

    # 6. 如果全局梯度范数达到或超过最大值，则执行梯度裁剪
    if total_norm >= max_l2_norm:

        # 计算所有梯度共用的缩放系数
        clip_coef = max_l2_norm / (total_norm + eps)

        # 7. 原地缩放每个参数张量的梯度
        for p in params:

            assert p.grad is not None

            p.grad.mul_(clip_coef)