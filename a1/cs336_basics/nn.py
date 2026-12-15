import math
import torch 
import torch.nn as nn

from einops import einsum, rearrange
from jaxtyping import Float, Int, Bool
from torch import Tensor
from collections.abc import Callable, Iterable
from typing import Optional


class Linear(nn.Module):
    def __init__(
            self,
            in_features: int,
            out_features: int,
            device=None,
            dtype=None,
    ):
        super().__init__()

        # 初始化权重矩阵 W，形状为 (out_features, in_features)
        self.weight = nn.Parameter(
            torch.empty(
                out_features,
                in_features,
                device=device,
                dtype=dtype,
            )
        )

        # 使用截断正态分布初始化权重
        std = math.sqrt(2.0 / (in_features + out_features))

        nn.init.trunc_normal_(
            self.weight,
            mean=0.0,
            std=std,
            a=-3 * std,
            b=3 * std,
        )

    # 对输入执行线性变换
    def forward(
            self,
            x: Float[Tensor, "... d_in"]
    ) -> Float[Tensor, "... d_out"]:
        # 执行线性变换：y = xW^T
        # return x @ self.weight.T
        return einsum(
            x,
            self.weight,
            "... d_in, d_out d_in -> ... d_out"
        )


class Embedding(nn.Module):
    def __init__(
            self,
            num_embeddings: int, # 词表大小
            embedding_dim: int, # d_model
            device=None, # 存储参数的设备
            dtype=None, # 参数的数据类型
    ):
        super().__init__()

        # 创建 Embedding 矩阵，形状为 (vocab_size, d_model)/ (num_embeddings, embedding_dim)
        self.weight = nn.Parameter(
            torch.empty(
                num_embeddings,
                embedding_dim,
                device=device,
                dtype=dtype,
            )
        )

        # 使用截断正态分布初始化权重
        nn.init.trunc_normal_(
            self.weight,
            mean=0.0,
            std=1.0,
            a=-3.0,
            b=3.0,
        )

    def forward(
            self,
            token_ids: Int[Tensor, "batch_size sequence_length"]
    ) -> Float[Tensor, "batch_size sequence_length embedding_dim"]:
        # 根据 Token ID 查找对应的 Embedding 向量
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    def __init__(
            self,
            d_model: int, # 模型隐藏维度
            eps: float = 1e-5, # 用于数值稳定的 Epsilon 值
            device=None,
            dtype=None,
    ):
        super().__init__()

        self.eps = eps

        # 创建可学习的增益参数 gi, 大小为(d_model,)
        self.weight = nn.Parameter(
            torch.ones(
                d_model,
                device=device,
                dtype=dtype,
            )
        )

    def forward(
    self,
    x: Float[Tensor, "... d_model"]
) -> Float[Tensor, "... d_model"]:
        in_dtype = x.dtype
        x = x.to(torch.float32)

        # 计算 RMS; 输入张量 x 形状：(batch_size, sequence_length, d_model)
        # 把张量 x 里的每一个元素都平方，然后沿着最后一个维度求平均值。求完平均值后，保持维度不消失（也就是保留那个维度并设为1）
        rms = torch.sqrt(
            x.pow(2).mean(dim=-1, keepdim=True) + self.eps
        )

        # RMS 归一化，并乘可学习参数
        result = (x / rms) * self.weight

        # 将结果转换回原始数据类型
        return result.to(in_dtype)
        
        
class SwiGLU(nn.Module):
    def __init__(
            self,
            d_model: int,
            d_ff: int,
            device=None,
            dtype=None
    ):
        super().__init__()

        # 三个线性变换
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)

    def forward(
            self,
            # ...：任意数量的前导维度，例如 batch_size、sequence_length
            # d_model：最后一个维度，即 Transformer 的隐藏维度
            x: Float[Tensor, "... d_model"] 
    ) -> Float[Tensor, "... d_model"]:
        # 第一条分支：W1 -> SiLU
        x1 = self.w1(x)
        x1 = x1 * torch.sigmoid(x1)

        # 第二条分支：W3
        x3 = self.w3(x)

        # GLU：逐元素相乘
        hidden = x1 * x3

        # 最后的线性变换 W2
        return self.w2(hidden)


class SiLUFeedForward(nn.Module):
    """
    普通 SiLU 前馈神经网络。

    结构：
        Linear -> SiLU -> Linear
    """

    def __init__(
            self,
            d_model: int,
            d_ff: int,
            device=None,
            dtype=None,
    ):
        super().__init__()

        # 两个线性变换
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)

    def forward(
            self,
            x: Float[Tensor, "... d_model"],
    ) -> Float[Tensor, "... d_model"]:

        # 1. 第一个线性变换
        hidden = self.w1(x)

        # 2. SiLU 激活
        hidden = hidden * torch.sigmoid(hidden)

        # 3. 第二个线性变换
        return self.w2(hidden)


class RotaryPositionalEmbedding(nn.Module):

    # 缓冲区类型注解
    cos_cached: Tensor
    sin_cached: Tensor

    def __init__(
            self,
            theta: float, # RoPE的 theta 值
            d_k: int, # Query 和 Key 向量的维度
            max_seq_len: int, # 输入序列的最大长度
            device=None,
    ):
        super().__init__()

        # RoPE 要求维度为偶数
        if d_k % 2 != 0:
            raise ValueError("d_k must be even")

        # 计算每组二维向量对应的指数：0, 2, 4, ..., d_k-2
        dim_indices = torch.arange(
            0, d_k, 2,  # (起始值, 结束值, 步长)
            device=device,
            dtype=torch.float32, # 后续这些索引大概率要去参与 exp() 等数学运算。如果用整数，计算时容易丢失精度或报错
        )

        # theta_{i,k} = i / Theta^((2k-2)/d)
        inv_freq = 1.0 / (theta ** (dim_indices / d_k))

        # 生成所有 Token 的位置
        positions = torch.arange(
            max_seq_len,
            device=device,
            dtype=torch.float32,
        )

        # 计算每个位置、每组维度对应的旋转角度
        angles = positions[:, None] * inv_freq[None, :] # Broadcasting

        # 预计算 cos 和 sin，注册为非持久化缓冲区
        self.register_buffer(
            "cos_cached",
            torch.cos(angles),
            persistent=False,
        )
        self.register_buffer(
            "sin_cached",
            torch.sin(angles),
            persistent=False,
        )

    def forward(
            self,
            x:Float[Tensor, "... seq_len d_k"],
            token_positions: Int[Tensor, "... seq_len"]
    ) -> Float[Tensor, "... seq_len d_k"]:

        # 根据 Token 位置获取对应的 cos 和 sin
        positions = token_positions.to(
            device=self.cos_cached.device,
            dtype=torch.long, # 64 位整数（int64）
        )

        cos = self.cos_cached[positions].to(dtype=x.dtype)
        sin = self.sin_cached[positions].to(dtype=x.dtype)

        # 将最后一个维度拆分成相邻的二维向量组
        x = rearrange(
            x,
            "... seq_len (d_pair two) -> ... seq_len d_pair two",
            two=2,
        )

        # 提取每组二维向量的两个元素
        x1 = x[..., 0] # 这里降维了
        x2 = x[..., 1]

        # 执行二维旋转
        rotated = torch.stack(
            [
                x1 * cos - x2 * sin,
                x1 * sin + x2 * cos,
            ],
            dim=-1, # 此时增加了一个维度，还没有恢复原来的形状，即最后加了一个维度 2：(batch_size, seq_len, d_k // 2, 2)
        )

        # 合并最后两个维度，恢复原始形状
        return rearrange(
            rotated,
            "... seq_len d_pair two -> ... seq_len (d_pair two)"
        )


def softmax(
        x: Float[Tensor, "..."],
        dim: int,
) -> Float[Tensor, "..."]:

    # 1. 找到指定维度的最大值
    max_value = torch.max(
        x,
        dim=dim,
        keepdim=True,
    ).values

    # 2. 减去最大值，提高数值稳定性
    x = x - max_value

    # 3. 计算指数
    exp_x = torch.exp(x)

    # 4. 计算指定维度的指数和
    sum_exp = torch.sum(
        exp_x,
        dim=dim,
        keepdim=True,
    )

    # 5. 归一化
    return exp_x / sum_exp


def scaled_dot_product_attention(
        Q: Float[Tensor, "... seq_len d_k"],
        K: Float[Tensor, "... seq_len d_k"],
        V: Float[Tensor, "... seq_len d_v"],
        mask: Bool[Tensor, "seq_len seq_len"] | None = None,
) -> Float[Tensor, "... seq_len d_v"]:
    
    # 1. 计算 QK^T
    scores = einsum(
        Q,
        K,
        "... q d, ... k d -> ... q k"
    )

    # 2. 缩放
    scores = scores / math.sqrt(Q.shape[-1])

    # 3. 应用 Mask
    if mask is not None:
        scores = scores.masked_fill(
            ~mask,
            -torch.inf # ~mask 为 True 的地方, 替换成 (-inf)
        )

    # 4. Softmax
    attention_weights = softmax(
        scores,
        dim=-1
    )

    # 5. 加权求和
    output = einsum(
        attention_weights,
        V,
        "... q k, ... k d -> ... q d"
    )

    return output


class MultiHeadSelfAttention(nn.Module):
    """
    使用因果掩码 (Causal Mask) 的多头自注意力机制。

    确保每个位置只能关注当前及之前位置的 Token,
    防止模型在训练时获取未来 Token 的信息。

    在训练阶段，可以在一次前向传播中并行计算
    所有位置的上下文表示。

    在推理阶段，则按照自回归顺序逐个生成 Token。
"""

    def __init__(
            self,
            d_model: int, # Transformer Block 输入的维度
            num_heads: int, # 多头自注意力中使用的注意力头数量
            rope: RotaryPositionalEmbedding | None=None, # 接收一个 RotaryPositionalEmbedding 类的实例或什么都不传
            device=None,
            dtype=None,
    ):
        super().__init__()

        # 检查注意力头以及模型维度能否被 Head 数量整除
        if num_heads <= 0:
            raise ValueError("num_heads must be positive")

        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.d_model = d_model
        self.num_heads = num_heads

        # 每个 Head 的维度
        self.d_head = d_model // num_heads # 整数除法，结果是向下取整的整数（int）

        # 四个线性投影矩阵
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype) # 实例化类
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)

        # RoPE
        self.rope = rope

    def forward(
            self,
            x:Float[Tensor, "... seq_len d_model"],
            token_positions: Int[Tensor, "... seq_len"] | None = None,
    ) -> Float[Tensor, "... seq_len d_model"]:

        seq_len = x.shape[-2]

        # 1. 计算 Q、K、V
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # 2. 将最后一个维度拆分为 Head 和 Head Dimension
        Q = rearrange(
            Q,
            "... seq_len (num_heads d_head) -> ... num_heads seq_len d_head",
            num_heads = self.num_heads,
        )

        K = rearrange(
                    K,
                    "... seq_len (num_heads d_head) -> ... num_heads seq_len d_head",
                    num_heads = self.num_heads,
                )

        V = rearrange(
                    V,
                    "... seq_len (num_heads d_head) -> ... num_heads seq_len d_head",
                    num_heads = self.num_heads,
                )

        # 3. 对 Q 和 K 应用 RoPE，不对 V 应用 RoPE
        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(
                    seq_len,
                    device=x.device,
                )

            # 在 Head 维度增加一个维度，使位置索引可以广播
            token_positions = token_positions.unsqueeze(-2)

            Q = self.rope(Q, token_positions)
            K = self.rope(K, token_positions)

        # 4. 创建因果 Mask
        # True 表示允许关注，False 表示禁止关注
        mask = torch.tril(
            # Mask 是用来遮蔽“词与词之间的注意力”的，而不是遮蔽“特征维度（d_head）”的，所以是 (seq_len, seq_len)
            torch.ones(
                seq_len,
                seq_len,
                dtype=torch.bool,
                device=x.device,
            )
        )

        # 5. 计算 Scaled Dot-Product Attention
        output = scaled_dot_product_attention(
            Q,
            K,
            V,
            mask,
        )

        # 6. 合并所有 Head
        output = rearrange(
            output,
            "... num_heads seq_len d_head -> ... seq_len (num_heads d_head)",
        )

        # 7. 最终输出投影
        return self.output_proj(output)


class TransformerBlock(nn.Module):

    def __init__(
            self,
            d_model: int,  # Transformer Block 输入的维度
            num_heads: int,  # 多头自注意力机制使用的注意力头数量
            d_ff: int,  # 逐位置前馈网络内部隐藏层的维度
            rope: RotaryPositionalEmbedding | None = None,
            device=None,
            dtype=None,
            use_rmsnorm: bool = True,  # 是否使用 RMSNorm
            norm_position: str = "pre",  # 支持："pre"：Pre-Norm；"post"：Post-Norm
            ffn_type: str = "swiglu", # swiglu or silu
    ):
        super().__init__()

        # 1. 参数合法性检查
        if norm_position not in ("pre", "post"):
            raise ValueError(
                "norm_position must be either 'pre' or 'post'"
            )

        self.norm_position = norm_position

        # 2. 第一个 RMSNorm
        if use_rmsnorm:
            self.ln1 = RMSNorm(
                d_model=d_model,
                device=device,
                dtype=dtype,
            )
        else:
            self.ln1 = nn.Identity()  # 不使用 RMSNorm，直接传递输入

        # 3. 因果掩码的多头自注意力机制
        self.attn = MultiHeadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            rope=rope,
            device=device,
            dtype=dtype,
        )

        # 4. 第二个 RMSNorm
        # 两个 RMSNorm 是独立的模块，各自拥有独立的可学习参数
        if use_rmsnorm:
            self.ln2 = RMSNorm(
                d_model=d_model,
                device=device,
                dtype=dtype,
            )
        else:
            self.ln2 = nn.Identity()  # 不使用 RMSNorm，直接传递输入

        # 5. 前馈神经网络
        if ffn_type == "swiglu":
            self.ffn = SwiGLU(
                d_model=d_model,
                d_ff=d_ff,
                device=device,
                dtype=dtype,
            )

        elif ffn_type == "silu":
            self.ffn = SiLUFeedForward(
                d_model=d_model,
                d_ff=d_ff,
                device=device,
                dtype=dtype,
            )

        else:
            raise ValueError(
                "ffn_type must be either 'swiglu' or 'silu'"
            )

    def forward(
            self,
            x: Float[Tensor, "... seq_len d_model"]
    ) -> Float[Tensor, "... seq_len d_model"]:

        if self.norm_position == "pre":

            # Pre-Norm：先归一化，再进行子层计算，最后执行残差连接
            x = x + self.attn(self.ln1(x))
            x = x + self.ffn(self.ln2(x))

        else:

            # Post-Norm：先进行子层计算和残差连接，再执行归一化
            x = self.ln1(x + self.attn(x))
            x = self.ln2(x + self.ffn(x))

        return x


class TransformerLM(nn.Module):

    def __init__(
            self,
            vocab_size: int, # 词表大小
            context_length: int, # 最大上下文长度
            num_layers: int, # 使用的 Transformer Block 的数量
            d_model: int, # Transformer Block 输入的维度
            num_heads: int, # 多头自注意力机制使用的注意力头数量
            d_ff: int,  # 逐位置前馈网络内部隐藏层的维度
            rope_theta: float,
            device=None,
            dtype=None,
            use_rmsnorm: bool = True, # 是否使用 rmsnorm
            norm_position: str = "pre", # 使用 pre or post norm
            use_rope: bool = True, # 是否使用 RoPE
            ffn_type: str = "swiglu", 
        ):
            super().__init__()

            self.vocab_size = vocab_size
            self.context_length = context_length
            self.num_layers = num_layers
            self.d_model = d_model

            # 参数合法性检查
            if num_heads <= 0:
                raise ValueError("num_heads must be positive")
            if d_model % num_heads != 0:
                raise ValueError("d_model must be divisible by num_heads")

            # 实例化
            # 1. Token Embedding
            self.token_embeddings = Embedding(
                num_embeddings=vocab_size,
                embedding_dim=d_model,
                device=device,
                dtype=dtype,
            )

            # 2. 创建 RoPE
            # 所有 Transformer Block 共享同一个 RoPE 实例
            rope = (
                RotaryPositionalEmbedding(
                    theta=rope_theta,
                    d_k=d_model // num_heads,
                    max_seq_len=context_length,
                    device=device,
                )
                if use_rope
                else None
            )

            # 3. 创建多个 Transformer Blocks
            self.layers = nn.ModuleList(
                [
                    TransformerBlock(
                        d_model=d_model,
                        num_heads=num_heads,
                        d_ff=d_ff,
                        rope=rope,
                        device=device,
                        dtype=dtype,
                        use_rmsnorm=use_rmsnorm,
                        norm_position=norm_position,
                        ffn_type=ffn_type,
                    )
                    for _ in range(num_layers)
                ]
            )

            # 4. 最终 RMSNorm
            self.ln_final = (
                RMSNorm(
                    d_model=d_model,
                    device=device,
                    dtype=dtype,
                )
                if use_rmsnorm
                else nn.Identity()
            )

            # 5. LM Head
            # 将 d_model 映射到 vocab_size
            self.lm_head = Linear(
                in_features=d_model,
                out_features=vocab_size,
                device=device,
                dtype=dtype,
            )

    def forward(
            self,
            token_ids: Int[Tensor, "... seq_len"], 
    ) -> Float[Tensor, "... seq_len vocab_size"]:
        
        # 1. Token Embedding
        x = self.token_embeddings(token_ids)

        # 2. 依次通过所有 Transformer Blocks
        for layer in self.layers:
            x = layer(x)

        # 3. Final RMSNorm
        x = self.ln_final(x)

        # 4. LM Head，输出 logits
        logits = self.lm_head(x)

        return logits


def cross_entropy(
        inputs: Float[Tensor, "... vocab_size"], # 预测的 logits
        targets: Int[Tensor, "..."] # 真实 Token 的整数索引，即 Token ID
) -> Float[Tensor, ""]: # 标量

    # 1. 减去每个位置 logits 中的最大值，提高数值稳定性
    max_logits = torch.max(
        inputs,
        dim=-1,
        keepdim=True,
    ).values

    shifted_logits = inputs - max_logits

    # 2. 计算 log(sum(exp(logits)))
    log_sum_exp = torch.log(
        torch.sum(
            torch.exp(shifted_logits),
            dim=-1,
        )
    )

    # 3. 提取真实 Token 对应的 logit
    target_logits = torch.gather(
        shifted_logits,
        dim=-1,
        index=targets.unsqueeze(-1),
    ).squeeze(-1)

    # 4. 计算每个位置的交叉熵损失
    losses = log_sum_exp - target_logits

    # 5. 对所有 Batch 维度取平均
    return torch.mean(losses) # 对所有 Batch 和序列位置的损失取平均


@torch.inference_mode() # 启用推理模式：控制 PyTorch 的自动求导机制（Autograd）
def generate(
    model: TransformerLM,
    prompt_ids: Int[Tensor, "prompt_len"],
    max_new_tokens: int,
    eos_token_id: int,
    context_length: int,
    temperature: float = 1.0,
    top_p: float | None = None,
) -> Int[Tensor, "generated_len"]:
    """
    使用语言模型以自回归方式生成 token

    Args:
        model: Transformer 语言模型
        prompt_ids: 包含提示词 token ID 的一维张量
        max_new_tokens: 允许生成的最大 token 数量
        eos_token_id: 表示 <|endoftext|> 的 token ID
        context_length: 模型能够接受的最大上下文长度
        temperature: 用于 softmax 缩放的温度参数
                     temperature = 1.0 表示标准 softmax
                     temperature = 0.0 表示贪心解码
        top_p: 核采样 (Nucleus Sampling) 的阈值
               None 表示不进行 top-p 过滤

    Returns:
        包含原始提示词 token 和新生成 token 的一维张量
    """

    # --------------------------------------------------
    # 1. 检查输入参数
    # --------------------------------------------------

    if prompt_ids.ndim != 1:
        raise ValueError("prompt_ids must be a 1D Tensor.")

    if prompt_ids.numel() == 0:
        raise ValueError("prompt_ids cannot be empty.")

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative.")

    if context_length <= 0:
        raise ValueError("context_length must be positive.")

    if context_length > model.context_length:
        raise ValueError(
            "context_length cannot exceed model.context_length."
        )

    if temperature < 0:
        raise ValueError("temperature must be non-negative.")

    if top_p is not None and not 0 < top_p <= 1:
        raise ValueError("top_p must be in the interval (0, 1].")

    if not 0 <= eos_token_id < model.vocab_size:
        raise ValueError("Invalid eos_token_id.")

    # --------------------------------------------------
    # 2. 获取模型所在设备
    # --------------------------------------------------

    device = next(model.parameters()).device # 获取模型的第一个参数张量的设备

    # 将 Prompt 转换为模型所需的 Long Tensor
    generated: Int[Tensor, "generated_len"] = (
        prompt_ids.to(device=device, dtype=torch.long).clone()
    )

    # 保存模型原来的训练状态
    was_training = model.training

    # 生成阶段不需要 Dropout 等训练行为
    model.eval() # 控制神经网络中某些模块的运行行为，例如 Dropout 和 BatchNorm

    try:

        # --------------------------------------------------
        # 3. 自回归生成循环
        # --------------------------------------------------

        for _ in range(max_new_tokens):

            # 3.1 获取当前输入序列
            # 如果序列超过模型的上下文长度，只保留最后 context_length 个 Token
            input_ids: Int[Tensor, "1 seq_len"] = (
                generated[-context_length:].unsqueeze(0)
            )

            # 3.2 Transformer 前向传播
            logits: Float[Tensor, "1 seq_len vocab_size"] = model(input_ids)

            # 3.3 只取最后一个位置的 Logits
            # 因为我们只需要预测下一个 Token
            next_token_logits: Float[Tensor, "vocab_size"] = (
                logits[0, -1, :]
            )

            # --------------------------------------------------
            # 4. Temperature Scaling
            # --------------------------------------------------

            if temperature == 0:
                """
                Argmax: 贪心解码策略
                """
                # 温度趋近于 0 时，选择 Logits 最大的 Token
                next_token: Int[Tensor, "1"] = (
                    torch.argmax(next_token_logits, dim=-1, keepdim=True) # argmax 返回最大值所在的位置（索引/ID）
                )

            else:

                # 4.1 调整 Logits 的温度
                scaled_logits: Float[Tensor, "vocab_size"] = (
                    # 即使以后使用 FP16 或 BF16 模型进行推理，也能够使用 FP32 计算 Softmax 和 Top-p 累计概率，减少数值精度问题
                    next_token_logits.float() / temperature 
                )

                # 4.2 Softmax：将 Logits 转换为概率分布
                probs: Float[Tensor, "vocab_size"] = (
                    torch.softmax(scaled_logits, dim=-1)
                )

                # --------------------------------------------------
                # 5. Top-p Sampling
                # --------------------------------------------------

                if top_p is not None and top_p < 1.0:

                    # 5.1 按照概率从大到小排序
                    sorted_probs, sorted_indices = torch.sort( # tensor([0.50, 0.25, 0.15, 0.07, 0.03])
                        probs,
                        descending=True,
                    )

                    # 5.2 计算累计概率
                    cumulative_probs = torch.cumsum( # tensor([0.50, 0.75, 0.90, 0.97, 1.00])
                        sorted_probs,
                        dim=-1,
                    )

                    # 5.3 计算每个 Token 之前的累计概率
                    cumulative_before = cumulative_probs - sorted_probs # tensor([0.00, 0.50, 0.75, 0.90, 0.97])

                    # 5.4 保留达到阈值前所需要的 Token
                    # 保留使累计概率首次达到或超过 top_p 的那个 Token 
                    keep_mask = cumulative_before < top_p # tensor([True, True, True, False, False]) / top_p = 0.8

                    # 5.5 将被过滤 Token 的概率设置为 0
                    filtered_sorted_probs = sorted_probs * keep_mask # 逐元素乘法

                    # 5.6 将排序后的概率恢复到原始词汇表顺序
                    # scatter() 根据指定的索引，将源 Tensor 中的元素写入目标 Tensor 的对应位置
                    probs = torch.zeros_like(probs).scatter(
                        dim=-1,
                        index=sorted_indices,
                        src=filtered_sorted_probs,
                    )

                    # 5.7 重新归一化，使概率之和等于 1
                    probs = probs / probs.sum()

                # --------------------------------------------------
                # 6. 根据概率分布随机采样
                # --------------------------------------------------

                """
                选择概率最大的 Token 只是文本生成的一种策略，称为 Greedy Decoding (贪心解码)
                而随机采样是为了增加生成文本的多样性，避免生成内容过于机械和重复
                """
                # 按照模型预测的概率进行加权随机采样
                next_token = torch.multinomial( # 多项分布采样
                    probs,
                    num_samples=1,
                )

            # --------------------------------------------------
            # 7. 将新 Token 添加到原始序列
            # --------------------------------------------------
            generated = torch.cat(
                [generated, next_token.reshape(1)],
                dim=0,
            )

            # --------------------------------------------------
            # 8. 检查是否生成结束 Token
            # --------------------------------------------------
            # 为什么会产生 eos_token_id? 
            # 因为在训练过程中，EOS 和其他普通 Token 一样，也会作为预测目标参与 Cross-Entropy Loss 的计算
            if next_token.item() == eos_token_id:
                break

    finally:

        # 恢复模型原来的训练状态
        model.train(was_training)

    # --------------------------------------------------
    # 9. 返回完整 Token 序列
    # --------------------------------------------------

    return generated

                



    
        



        





        


        



    
        



            

