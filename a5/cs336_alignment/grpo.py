from typing import Literal

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import PreTrainedTokenizerBase, PreTrainedModel
from collections.abc import Callable

import torch.nn.functional as F


def tokenize_prompt_and_output(
        prompt_strs: list[str],
        output_strs: list[str],
        tokenizer: PreTrainedTokenizerBase,
) -> dict[str, torch.Tensor]:
    """
    对 prompt 和 response 分别进行分词，
    构建自回归训练数据及 response mask。
    """

    sequences = []
    masks = []

    for prompt, output in zip(prompt_strs, output_strs, strict=True):

        # 1. 分别进行分词，不添加特殊 token
        prompt_ids = tokenizer.encode(
            prompt, 
            add_special_tokens=False,
        )
        output_ids = tokenizer.encode(
            output,
            add_special_tokens=False,
        )

        # 2. 拼接 prompt 和 output
        sequence = prompt_ids + output_ids
 
        # 3. 构建与完整序列对齐的 mask
        mask = (
            [False] * len(prompt_ids)
            + [True] * len(output_ids)
        )

        sequences.append(
            torch.tensor(sequence, dtype=torch.long) # 将 token ID 列表转换为 64 位整数张量
        )
        masks.append(
            torch.tensor(mask, dtype=torch.bool) # 将布尔列表转换为布尔张量
        )

    # 4. 对 token 序列进行右侧 padding
    pad_token_id = tokenizer.pad_token_id

    assert isinstance(pad_token_id, int), "Invalid pad_token_id"
    sequences = pad_sequence(
        sequences,
        batch_first=True,
        padding_value=pad_token_id,
    )

    # 5. 对 mask 进行右侧 padding
    masks = pad_sequence(
        masks,
        batch_first=True,
        padding_value=0,
    )

    # 6. 构建移位后的输入、标签和 response mask
    # Tensor Shape: (batch_size, max(prompt_and_output_lens) - 1)
    return {
        "input_ids": sequences[:, :-1],
        "labels": sequences[:, 1:],
        "response_mask": masks[:, 1:],
    }


def get_response_log_probs(
        model: torch.nn.Module,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
    """
    计算每个目标 token 的条件对数概率，
    并可选地计算每个位置的预测分布熵。

    Args:
        model: Hugging Face 因果语言模型。
        input_ids: (B, T)，拼接、填充并移位后的输入 token IDs。
        labels: (B, T)，与 input_ids 对齐的目标 token IDs。
        return_token_entropy: bool，是否计算预测分布的熵。

    Returns:
        dict[str, torch.Tensor]:
            log_probs: (B, T)，目标 token 的条件对数概率。
            token_entropy: (B, T)，每个位置上整个词表的预测分布熵，
                仅当 return_token_entropy=True 时返回。

    其中：
        B = batch_size
        T = sequence_length（移位后的序列长度）
        V = vocab_size（模型输出 logits 的词表维度）

    注意：
        模型与输入张量应位于兼容的设备上。
        不需要计算梯度时，由调用方使用 inference mode。
    """

    # 1. 模型前向传播
    # Shape: (B, T, V)
    logits = model(input_ids).logits

    # 2. 计算整个词表的对数概率
    # Shape: (B, T, V)
    all_log_probs = F.log_softmax(logits, dim=-1)

    # 3. 提取每个 label 对应的对数概率
    # Shape: (B, T)
    log_probs = torch.gather(
        all_log_probs,
        dim=-1,
        index=labels.unsqueeze(-1),
    ).squeeze(-1)

    result = {"log_probs": log_probs}

    # 4. 计算每个位置的熵
    if return_token_entropy:
        probs = all_log_probs.exp()
        token_entropy = -(probs * all_log_probs).sum(dim=-1)

        result["token_entropy"] = token_entropy

    return result


def compute_rollout_rewards(
        reward_fn: Callable[[str, str], dict[str, float]], # 表示 reward_fn 是一个接收两个字符串、返回一个字典的可调用对象
        rollout_responses: list[str], # 每批采样的 Prompt 数量 x 每个 Prompt 生成的 Response 数量
        repeated_ground_truths: list[str], # 长度为 rollout_batch_size
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    计算每个 rollout response 的原始奖励，
    并统计整个 rollout batch 的奖励指标。

    Args:
        reward_fn: 奖励函数，接收模型回答和标准答案，
            返回包含 reward、format_reward、answer_reward 的字典。
        rollout_responses: 长度为 B * G 的模型回答列表。
        repeated_ground_truths: 长度为 B * G 的标准答案列表，
            每个问题的标准答案重复 G 次。

    Returns:
        raw_rewards: (B * G,)，未经归一化的原始奖励。
        metadata: dict[str, float]，总奖励、格式奖励和答案奖励的均值。

    其中：
        B = n_prompts_per_rollout_batch
        G = group_size
        rollout_batch_size = B * G
    """

    rewards = []
    format_rewards = []
    answer_rewards = []

    # 1. 对每个 rollout response 进行评分
    for response, ground_truth in zip(
        rollout_responses,
        repeated_ground_truths,
        strict=True,
    ):
        scores = reward_fn(response, ground_truth)

        rewards.append(scores["reward"])
        format_rewards.append(scores["format_reward"])
        answer_rewards.append(scores["answer_reward"])

    # 2. 将原始奖励转换为张量（之前是 Python list）
    # Shape: (rollout_batch_size,)
    raw_rewards = torch.tensor(
        rewards,
        dtype=torch.float32,
    )

    # 3. 统计整个 rollout batch 的奖励指标
    metadata = {
        "mean_reward": raw_rewards.mean().item(),
        "mean_format_reward": sum(format_rewards) / len(format_rewards),
        "mean_answer_reward": sum(answer_rewards) / len(answer_rewards),
    }

    return raw_rewards, metadata


def compute_group_normalized_rewards(
        # rollout_batch_size = n_prompts_per_rollout_batch * group_size
        raw_rewards: torch.Tensor, # Shape: (rollout_batch_size,)
        group_size: int, # 每个问题（每个组）对于的回答数量
        baseline: Literal["mean", "none"] = "mean",
        advantage_eps: float = 1e-6,
        advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    对原始奖励进行组内处理，计算 Advantages。
    支持 Standard GRPO、Dr. GRPO、RFT 和 MaxRL。

    Args:
        raw_rewards: (B * G,)，未经归一化的原始奖励。
        group_size: int，每个问题生成的回答数量 G。
        baseline: "mean" 减去组内均值，"none" 不减基线。
        advantage_eps: float，防止归一化时除以零的小常数。
        advantage_normalizer: "std" 除以 (group_std + advantage_eps)，"none" 不缩放。

    Returns:
        advantages: (B * G,)，每条回答的优势值。
        metadata: dict[str, float]，组内奖励统计信息。

    其中：
        B = n_prompts_per_rollout_batch
        G = group_size
        rollout_batch_size = B * G
    """

    # 1. 检查当前支持的 GRPO 变体
    if baseline not in ("mean", "none"):
        raise NotImplementedError(f"Unsupported baseline: {baseline}")

    if advantage_normalizer not in ("std", "none", "mean"):
        raise NotImplementedError(
            f"Unsupported advantage_normalizer: {advantage_normalizer}"
         )

    if group_size < 2:
        raise ValueError("group_size must be at least 2.")

    # 2. 将一维奖励恢复为二维分组
    # Shape: (B * G,) -> (B, G)
    grouped_rewards = raw_rewards.reshape(-1, group_size)

    # 3. 计算组内均值和标准差
    # Shape: (B, G) -> (B, 1)
    group_mean = grouped_rewards.mean(dim=-1, keepdim=True)
    group_std = grouped_rewards.std(dim=-1, keepdim=True)

    # 4. 先减去基线，再按需缩放
    # Shape: (B, G)
    if baseline == "mean":
        advantages = grouped_rewards - group_mean
    else:
        advantages = grouped_rewards

    # 5. 根据 advantage_normalizer 进行归一化
    if advantage_normalizer == "std":
        advantages = advantages / (group_std + advantage_eps)
    elif advantage_normalizer == "mean":
        advantages = advantages / (group_mean + advantage_eps)

    # 6. 统计组内奖励指标
    metadata = {
        "mean_group_std": group_std.mean().item(),
        "zero_std_fraction": (group_std == 0).float().mean().item(),
    }

    # 7. 将 Advantage 恢复为一维张量
    # Shape: (B, G) -> (B * G,)
    return advantages.flatten(), metadata


def compute_policy_gradient_loss(
        raw_rewards_or_advantages: torch.Tensor,
        policy_log_probs: torch.Tensor,
        importance_reweighting_method: Literal[
            "none", "noclip", "grpo", "gspo"
        ] = "none", # 默认假设所有 rollouts 都是 on-policy
        old_log_probs: torch.Tensor | None = None,
        cliprange: float | None = None,
        response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    根据原始奖励或 Advantages 计算逐 token 的策略梯度损失。

    Args:
        raw_rewards_or_advantages: (N,) 或 (N, 1)，
            每条 Response 的原始奖励或 Advantage。
        policy_log_probs: (N, T)，当前策略的 token 对数概率。
        importance_reweighting_method: 重要性重加权方式。
            "none": 不进行重要性重加权。
            "noclip": Token 级别的重要性重加权，不裁剪。
            "grpo": Token 级别的重要性重加权与 PPO/GRPO 裁剪。
            "gspo": Sequence 级别的重要性重加权与裁剪。
        old_log_probs: (N, T)，旧策略的 token 对数概率。
            使用重要性重加权时必须提供。
        cliprange: float，裁剪参数 epsilon。
            使用 "grpo" 或 "gspo" 时必须提供。
        response_mask: (N, T)，Response Token 掩码，
            用于 GSPO 几何平均计算和有效 Token 的裁剪统计。

    Returns:
        per_token_policy_gradient_loss: (N, T)，逐 token 损失。
        metadata: dict[str, torch.Tensor]，损失相关统计信息。

    其中：
        N = batch_size（当前批次的 Response 数量）
        T = sequence_length
    """

    # 1. 检查重要性重加权方式
    if importance_reweighting_method not in (
        "none", "noclip", "grpo", "gspo"
    ):
        raise ValueError(
            f"Unsupported importance_reweighting_method: "
            f"{importance_reweighting_method}"
        )

    # 2. 统一奖励或 Advantage 的形状
    # Shape: (N,) -> (N, 1)
    if raw_rewards_or_advantages.ndim == 1:
        raw_rewards_or_advantages = (
            raw_rewards_or_advantages.unsqueeze(-1)
        )

    # Advantage 在当前策略更新过程中视为常数
    advantages = raw_rewards_or_advantages.detach() # 返回一个脱离计算图的新 Tensor

    # 初始化损失相关统计信息
    metadata: dict[str, torch.Tensor] = {}

    # 3. 不进行重要性重加权
    # On-policy 或 naive off-policy
    if importance_reweighting_method == "none":

        # Shape: (N, 1) * (N, T) -> (N, T)
        # 两者的区别在于期望的采样分布，括号内部的损失计算完全相同
        per_token_policy_gradient_loss = (
            -advantages * policy_log_probs
        )

        return per_token_policy_gradient_loss, metadata # 无需记录裁剪等统计指标

    # 4. 检查 Off-policy 所需参数
    if old_log_probs is None:
        raise ValueError(
            "old_log_probs must be provided for importance reweighting."
        )

    if old_log_probs.shape != policy_log_probs.shape:
        raise ValueError(
            "old_log_probs and policy_log_probs must have the same shape."
        )

    # 5. 计算重要性权重
    # w_t = pi_theta / pi_old
    #     = exp(log pi_theta - log pi_old)
    #
    # 使用 float32 进行概率比计算，提高数值稳定性。
    # 旧策略固定，不参与梯度传播。
    # Shape: (N, T)
    log_ratio = (
        policy_log_probs.float()
        - old_log_probs.detach().float()
    )

    if importance_reweighting_method == "gspo":

        # 5.1 检查 Response Mask
        # GRPO: 用于准确统计裁剪比例
        # GSPO: 用于计算重要性权重及统计裁剪比例
        if response_mask is None:
            raise ValueError("response_mask must be provided for GSPO.")

        if response_mask.shape != policy_log_probs.shape:
            raise ValueError(
                "response_mask and policy_log_probs "
                "must have the same shape."
            )

        # 5.2 获取有效 Response Token
        # Shape: (N, T)
        valid_mask = response_mask.bool()

        # 5.3 计算每条 Response 的有效长度
        # Shape: (N, T) -> (N, 1)
        response_lengths = valid_mask.sum(
            dim=-1, keepdim=True
        ).clamp_min(1)

        # 5.4 排除 Prompt 和 Padding Token
        # Shape: (N, T)
        masked_log_ratio = log_ratio.masked_fill(
            ~valid_mask, 0.0
        )

        # 5.5 计算平均对数概率比
        # Shape: (N, T) -> (N, 1)
        mean_log_ratio = (
            masked_log_ratio.sum(dim=-1, keepdim=True)
            / response_lengths
        )

        # 5.6 计算序列级几何平均重要性权重
        # Shape: (N, 1)
        sequence_ratio = torch.exp(mean_log_ratio)

        # 5.7 同一条 Response 的所有 Token 共享权重
        # Shape: (N, 1) -> (N, T)
        ratio = sequence_ratio.expand_as(policy_log_probs)

    else:
        # noclip 或 grpo 使用 Token 级重要性权重
        # Shape: (N, T)
        ratio = torch.exp(log_ratio)

    # 6. 计算未裁剪的代理目标函数
    # J = w_t * A
    # Shape: (N, T) * (N, 1) -> (N, T)
    unclipped_objective = ratio * advantages

    # 7. Off-policy Token-level Reweighting，不裁剪
    # 对应公式 (56)
    if importance_reweighting_method == "noclip":

        per_token_policy_gradient_loss = -unclipped_objective

        return per_token_policy_gradient_loss, metadata

    # # 8. Off-policy GRPO / GSPO Clipping
    # 对应公式 (57) 和 (62)
    if cliprange is None or cliprange < 0:
        raise ValueError(
            "cliprange must be provided and non-negative "
            "for GRPO or GSPO."
        )

    # 8.1 将重要性权重裁剪到 [1 - epsilon, 1 + epsilon]
    # Shape: (N, T)
    clipped_ratio = torch.clamp(
        ratio,
        min=1.0 - cliprange,
        max=1.0 + cliprange,
    )

    # 8.2 计算裁剪后的代理目标函数项
    # Shape: (N, T)
    clipped_objective = clipped_ratio * advantages

    # 8.3 逐 Token 选择两个代理目标函数项中的较小值
    # 正优势限制上界，负优势限制下界
    # 取负号，将最大化目标函数转换为最小化损失函数
    per_token_policy_gradient_loss = -torch.minimum(
        unclipped_objective,
        clipped_objective,
    )

    # 9. 统计实际发生裁剪的有效 Response Token 数量
    # 仅用于实验日志，不参与梯度传播
    with torch.no_grad():

        # 当裁剪项严格小于原始项时，裁剪实际生效
        clipped_mask = clipped_objective < unclipped_objective

        # 排除 Prompt 和 Padding Token
        if response_mask is not None:
            valid_mask = response_mask.bool() # 0 转换为 False，非零值转换为 True

            metadata["clip_count"] = (
                clipped_mask & valid_mask # 只有两个位置均为 True 时，结果才为 True
            ).sum()

            metadata["clip_total"] = valid_mask.sum() # Response 的总 Token 数

        else:
            # 未提供掩码时，统计所有 Token
            metadata["clip_count"] = clipped_mask.sum()

            metadata["clip_total"] = torch.tensor(
                clipped_mask.numel(),
                device=clipped_mask.device,
            )

    return per_token_policy_gradient_loss, metadata
 

def aggregate_loss_across_microbatch(
        per_token_policy_gradient_loss: torch.Tensor,
        mask: torch.Tensor,
        loss_normalization: Literal["sequence", "constant"] = "sequence",
        normalization_constant: int | None = None,
) -> torch.Tensor:
    """
    根据 Response Mask 和归一化策略，聚合逐 token 的策略梯度损失。
    支持 Standard GRPO 和 Dr. GRPO。

    Args:
        per_token_policy_gradient_loss: (N, T)，逐 token 损失。
        mask: (N, T)，Response Token 掩码。
        loss_normalization: 损失归一化方式。
            "sequence": 先对每条序列的有效 Token 求平均，再对所有序列求平均。
            "constant": 对所有有效 Token 的损失求和，再除以固定常数。
        normalization_constant: int | None，常数归一化的分母。

    Returns:
        loss: ()，聚合后的标量损失，保留梯度计算图。

    其中：
        N = batch_size（当前 Microbatch 的 Response 数量）
        T = sequence_length
    """

    # 1. 检查损失归一化方式
    if loss_normalization not in ("sequence", "constant"):
        raise NotImplementedError(
            f"Unsupported loss_normalization: {loss_normalization}"
        )

    # 2. 排除 Prompt 和 Padding 位置的损失
    # Shape: (N, T)
    masked_loss = per_token_policy_gradient_loss * mask

    # 3. Dr. GRPO：常数归一化
    if loss_normalization == "constant":
        if normalization_constant is None or normalization_constant <= 0:
            raise ValueError(
                "normalization_constant must be positive."
            )

        # 对所有有效 Token 的损失求和，再除以固定常数``
        # Shape: (N, T) -> ()
        return masked_loss.sum() / normalization_constant

    # 4. Standard GRPO：序列长度归一化
    # 计算每条序列的损失总和及有效 Token 数量
    # Shape: (N, T) -> (N,)
    sequence_loss_sum = masked_loss.sum(dim=-1)
    response_lengths = mask.sum(dim=-1)

    # 对每条序列的有效 Token 求平均，防止除零
    # Shape: (N,)
    sequence_loss = sequence_loss_sum / response_lengths.clamp_min(1)

    # 5. 对所有序列求平均
    # Shape: (N,) -> ()
    return sequence_loss.mean()


def grpo_train_step(
        model: torch.nn.Module,
        tokenizer: PreTrainedTokenizerBase,
        optimizer: torch.optim.Optimizer,
        gradient_accumulation_steps: int, # 每次参数更新包含的 Microbatch 数量
        max_grad_norm: float | None, 
        reward_fn: Callable[[str, str], dict[str, float]],
        repeated_prompts: list[str],
        rollout_responses: list[str],
        repeated_ground_truths: list[str],
        group_size: int,
        # 奖励归一化
        baseline: Literal["mean", "none"] = "mean",
        advantage_eps: float = 1e-6,
        advantage_normalizer: Literal["std", "none", "mean"] = "std",
        # 重要性重加权与裁剪
        importance_reweighting_method: Literal[
            "none", "noclip", "grpo", "gspo"
        ] = "none",
        old_log_probs: torch.Tensor | None = None,
        cliprange: float | None = None,
        # 损失归一化
        loss_normalization: Literal["sequence", "constant"] = "sequence",
        normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """
    执行一次 On-policy 或 Off-policy GRPO 及其变体的训练步骤，
    包括奖励计算、优势归一化、零优势序列过滤、
    重要性重加权、梯度累积、梯度裁剪和参数更新。

    支持 Standard GRPO、GRPO_constant、Dr. GRPO、RFT 和 MaxRL，
    以及 Off-policy Naive、Noclip、GRPO 和 GSPO。

    Args:
        model: 需要训练的 Hugging Face 模型。
        tokenizer: 用于分词的分词器。
        optimizer: 模型优化器。
        gradient_accumulation_steps: 过滤前每次参数更新包含的 Microbatch 数量。
        max_grad_norm: 梯度范数上限，None 表示不裁剪。
        reward_fn: 奖励函数。
        repeated_prompts: 长度为 B * G 的 Prompt 列表。
        rollout_responses: 长度为 B * G 的模型回答列表。
        repeated_ground_truths: 长度为 B * G 的标准答案列表。
        group_size: 每个问题生成的回答数量 G。
        baseline: 奖励基线类型。
            "mean" 减去组内均值。
            "none" 不减基线。
        advantage_eps: 防止归一化时除以零的小常数。
        advantage_normalizer: 优势归一化方式。
            "std" 除以 (group_std + advantage_eps)。
            "mean" 除以 (group_mean + advantage_eps)。
            "none" 不缩放。
        importance_reweighting_method: 重要性重加权方式。
            "none" 不进行重要性重加权。
            "noclip" Token 级重要性重加权，不裁剪。
            "grpo" Token 级重要性重加权与裁剪。
            "gspo" Sequence 级重要性重加权与裁剪。
        old_log_probs: (N, T)，旧策略的 Token 对数概率。
            使用重要性重加权时必须提供。
            应与过滤前的 Response 顺序和移位后的 labels 对齐。
        cliprange: 重要性权重裁剪参数 epsilon。
            使用 "grpo" 或 "gspo" 时必须提供。
        loss_normalization: 损失归一化方式。
            "sequence" 先对每条序列的有效 Response Token 求平均，
                再对所有序列求平均。
            "constant" 将有效 Response Token 的损失总和除以固定常数。
        normalization_constant: 常数归一化的全局分母，
            当 loss_normalization="constant" 时必须提供。

    Returns:
        loss: ()，经过梯度累积调整后的整个训练 Batch 的损失。
        metadata: 奖励、优势、梯度范数、Token 熵和裁剪比例等统计信息。

    其中：
        B = 当前训练 Batch 中的 Prompt 数量
        G = group_size
        N = batch_size = B * G（过滤前的序列数量）
        M = microbatch_size
        T = sequence_length
        num_kept = 过滤后 Advantage 非零的序列数量

    注意：
        在当前完整训练 Batch 上计算 Advantage 后再进行过滤。
        过滤后仍使用原始 Batch 的归一化分母，保持梯度缩放一致。
        old_log_probs 必须与过滤后的 Response 保持对应关系。
        Token 熵和裁剪比例仅统计实际参与前向传播的有效 Response Token。
    """

    # 1. 检查当前支持的 GRPO 变体
    # 1.1 检查重要性重加权方式
    method = importance_reweighting_method

    if method not in ("none", "noclip", "grpo", "gspo"):
        raise ValueError(
            f"Unsupported importance_reweighting_method: {method}"
        )

    # 1.2 检查旧策略的 Token 对数概率
    if method == "none":
        old_log_probs = None

    elif old_log_probs is None or old_log_probs.ndim != 2:
        raise ValueError(
            "old_log_probs must have shape (N, T)."
        )

    elif old_log_probs.size(0) != len(rollout_responses):
        raise ValueError(
            "Expected one row of old_log_probs per original response."
        )

    # 1.3 检查重要性权重裁剪参数
    use_clipping = method in ("grpo", "gspo")

    if use_clipping and (cliprange is None or cliprange < 0):
        raise ValueError(
            "cliprange must be provided and non-negative "
            "for GRPO or GSPO."
        )

    # 1.4 检查损失归一化方式
    if loss_normalization not in ("sequence", "constant"):
        raise NotImplementedError(
            f"Unsupported loss_normalization: {loss_normalization}"
        )

    if loss_normalization == "constant":
        if normalization_constant is None or normalization_constant <= 0:
            raise ValueError(
                "normalization_constant must be positive."
            )

    # 2. 获取模型所在设备及原始 Batch 大小
    device = next(model.parameters()).device
    batch_size = len(rollout_responses)

    if not 1 <= gradient_accumulation_steps <= batch_size:
        raise ValueError("Invalid gradient_accumulation_steps.")

    # 3. 计算当前训练 Batch 的原始奖励
    # Shape: (N,)
    raw_rewards, reward_metadata = compute_rollout_rewards(
        reward_fn=reward_fn,
        rollout_responses=rollout_responses,
        repeated_ground_truths=repeated_ground_truths,
    )

    # 4. 计算组内归一化后的 Advantage
    # 组内归一化后的 Advantage，表示某一条回答相对于同一道题的其他回答，表现得有多好或多差
    # 必须在划分 Microbatch 之前完成，避免破坏原有分组
    # Shape: (N,) -> (N,)
    advantages, advantage_metadata = compute_group_normalized_rewards(
        raw_rewards=raw_rewards,
        group_size=group_size,
        baseline=baseline,
        advantage_eps=advantage_eps,
        advantage_normalizer=advantage_normalizer,
    )

    # 4.1 找出 Advantage 非零的序列
    # Advantage 为零的序列对策略梯度没有贡献，可以跳过前向传播
    # Shape: (N,)
    keep_mask = advantages != 0

    # 获取需要保留的序列索引
    keep_indices = keep_mask.nonzero(as_tuple=True)[0].tolist()

    # 4.2 同步过滤 Prompt、Response 和 Advantage
    repeated_prompts = [
        repeated_prompts[i] for i in keep_indices
    ]

    rollout_responses = [
        rollout_responses[i] for i in keep_indices
    ]

    # Shape: (N,) -> (num_kept,)
    advantages = advantages[keep_mask].to(device)

    # 4.3 记录过滤后实际参与训练的序列数量
    # 保留原始 batch_size，用于后续损失归一化
    num_kept = len(keep_indices) 

    # 5. 初始化损失、Token 熵和有效 Token 数量
    # Shape: ()，标量张量
    total_loss = torch.zeros((), device=device)
    total_entropy = torch.zeros((), device=device)
    total_tokens = torch.zeros((), device=device)

    # 清空已有梯度
    optimizer.zero_grad(set_to_none=True)

    # 提前初始化，避免跳过 Microbatch 循环后 loss_metadata 未定义
    loss_metadata: dict[str, torch.Tensor] = {}

    # 5.1 初始化整个 Batch 的裁剪统计量
    if use_clipping:

        # 实际触发裁剪的有效 Response Token 数量
        clip_count = torch.zeros(
            (), dtype=torch.long, device=device
        )

        # 参与裁剪统计的有效 Response Token 总数
        clip_total = torch.zeros_like(clip_count)

    # 5.2 处理整个 Batch 的 Advantage 均为零的情况
    if num_kept == 0:

        # 跳过模型前向传播和反向传播，显式构造零梯度
        # 保证 AdamW 正常更新 step、一阶矩和二阶矩
        # 与未过滤零优势序列时的优化器更新行为保持一致
        for group in optimizer.param_groups:
            for param in group["params"]:
                if param.requires_grad:
                    # 模拟所有 Advantage 均为零时反向传播产生的零梯度
                    param.grad = torch.zeros_like(param)

    # 6. 遍历 Microbatch，执行梯度累积
    for i in range(gradient_accumulation_steps):

        # 6.1 按照原始 Batch 大小划分 Microbatch
        # 保持原有 Microbatch 大小，减少实际梯度累积次数
        start = i * batch_size // gradient_accumulation_steps

        # 所有有效序列均已处理完毕，提前结束梯度累积
        if start >= num_kept:
            break

        # 防止最后一个 Microbatch 超出有效序列数量
        end = min(
            (i + 1) * batch_size // gradient_accumulation_steps,
            num_kept,
        ) # 最后一个 Microbatch 不满也可以正常处理

        # 6.2 分词并构建输入、标签和 Response Mask
        batch = tokenize_prompt_and_output(
            prompt_strs=repeated_prompts[start:end],
            output_strs=rollout_responses[start:end],
            tokenizer=tokenizer,
        )

        # 将张量移动到模型所在设备
        # Shape: (M, T)
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        response_mask = batch["response_mask"].to(device)

        # 6.3 模型前向传播，计算 Token 对数概率和熵
        # Shape: (M, T)
        outputs = get_response_log_probs(
            model=model,
            input_ids=input_ids,
            labels=labels,
            return_token_entropy=True,
        )

        # Token 熵仅用于日志记录，不参与反向传播
        token_entropy = outputs.pop("token_entropy").detach()

        # 6.4 获取当前 Microbatch 对应的旧策略对数概率
        micro_old_log_probs = None

        if old_log_probs is not None:

            # 获取过滤前的原始 Response 索引
            rows = keep_indices[start:end]

            # 当前 Microbatch 的序列长度
            T = labels.size(1)

            if old_log_probs.size(1) < T:
                raise ValueError(
                    "old_log_probs is shorter than labels."
                )

            # 按原始样本索引取出旧概率，并截取当前序列长度
            # Shape: (N, T_full) -> (M, T)
            micro_old_log_probs = (
                old_log_probs.detach()[rows, :T].to(device)
            )

        # 6.4.1 计算逐 Token 的策略梯度损失
        per_token_loss, micro_metadata = compute_policy_gradient_loss(
            raw_rewards_or_advantages=advantages[start:end],
            policy_log_probs=outputs["log_probs"],
            importance_reweighting_method=importance_reweighting_method,
            old_log_probs=micro_old_log_probs,
            cliprange=cliprange,
            response_mask=response_mask,
        )

        # 6.4.2 累积当前 Microbatch 的裁剪统计量
        if use_clipping:
            clip_count += micro_metadata["clip_count"]
            clip_total += micro_metadata["clip_total"]

        # 6.5 聚合当前 Microbatch 的损失
        microbatch_loss = aggregate_loss_across_microbatch(
            per_token_policy_gradient_loss=per_token_loss,
            mask=response_mask,
            loss_normalization=loss_normalization,
            normalization_constant=normalization_constant,
        )

        # 6.6 根据损失归一化方式调整梯度累积
        # 保证过滤前后使用相同的全局归一化分母
        if loss_normalization == "sequence":

            # 当前 Microbatch 已对序列求平均
            # 按实际样本数量占原始 Batch 的比例缩放
            loss = microbatch_loss * ((end - start) / batch_size)

        else:
            # Constant Normalization 已除以全局归一化常数
            # 直接累积，无需再次缩放
            loss = microbatch_loss

        # 6.7 反向传播，将梯度累积到模型参数的 .grad 中
        loss.backward()

        # 用于日志记录的统计信息
        total_loss += loss.detach()

        # 仅统计有效 Response Token 的熵，排除 Prompt 和 Padding
        total_entropy += (
            token_entropy * response_mask
        ).sum(dtype=torch.float32)

        total_tokens += response_mask.sum()

    # 7. 计算梯度范数并进行梯度裁剪
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=(
            max_grad_norm
            if max_grad_norm is not None
            else float("inf")
        ),
    )

    # 8. 使用累积后的梯度更新一次模型参数
    optimizer.step()

    # 9. 清空梯度，为下一次训练步骤做准备
    optimizer.zero_grad(set_to_none=True)

    # 10. 汇总整个 Batch 的训练统计指标
    # 10.1 计算整个 Batch 的裁剪比例
    if use_clipping:

        loss_metadata["clip_count"] = clip_count
        loss_metadata["clip_total"] = clip_total

        # Clip Fraction = 实际裁剪的 Token 数 / 有效 Token 总数
        # 当所有 Advantage 均为零时，使用 0 作为占位值
        loss_metadata["clip_fraction"] = (
            clip_count / clip_total.clamp_min(1)
        )

    # 10.2 合并所有训练统计信息
    metadata = {
        **reward_metadata,
        **advantage_metadata,
        **loss_metadata,
        "grad_norm": grad_norm.detach(),
        "token_entropy": total_entropy / total_tokens.clamp_min(1),
    }

    return total_loss, metadata

