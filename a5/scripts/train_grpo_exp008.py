"""CS336 A5 §6.4 · EXP-008 · GSM8K 上的 32× Off-policy GRPO。

在 a5 根目录运行
    python -m scripts.train_grpo_exp008 --self-test
    python -m scripts.train_grpo_exp008 --variant offpolicy_clip --seed 0 --check
    python -m scripts.train_grpo_exp008 --variant offpolicy_clip --seed 0 --swanlab

--steps 统计采样轮数，Step 0 只验证。默认每轮采样 32 道题，每题 8 条回答，
先固定旧策略概率，再按完整题组执行 32 次独立的参数更新。默认双卡 vLLM，
也支持 --backend hf 单卡调试。本文件复用项目的 grpo.py，无需导入 EXP-007。

metrics.jsonl 每轮一行，updates.jsonl 每次更新一行，rollouts.jsonl 保存样例。
--save-every 50 滚动保存 last.pt，--recovery-only 在正常完成后清理临时断点。
恢复时传入可信的 --resume PATH 和新的 --output 父目录，--steps 为目标总轮数。
续跑会新建 SwanLab 记录，完整的本地 JSONL 历史随断点恢复。
"""

import argparse
import hashlib
import inspect
import json
import math
import os
import random
import shutil
import socket
import sys
import tempfile
from pathlib import Path
from time import perf_counter


# ============================================================
# 1. 统一实验配置。四种方法共享标准 GRPO 的 Advantage 和序列归一化。
# ============================================================

# (importance_reweighting_method, 默认 cliprange)
# 字典分别保存重要性重加权方法和默认裁剪范围
VARIANTS = {
    "offpolicy_naive":  ("none",   None),
    "offpolicy_noclip": ("noclip", None),
    "offpolicy_clip":   ("grpo",   0.2),
    "offpolicy_gspo":   ("gspo",   3e-4),
}


def configure_variant(args: argparse.Namespace) -> None:
    """将最终生效的超参数写回 args，保证日志、断点和实际训练共用同一份配置。"""
    method, default_clip = VARIANTS[args.variant]
    args.importance_reweighting_method = method
    if args.cliprange is None:
        args.cliprange = default_clip
    args.baseline = "mean"
    args.advantage_normalizer = "std"
    args.advantage_eps = 1e-6
    args.loss_normalization = "sequence"
    args.normalization_constant = None
    args.updates_per_rollout = args.rollout_batch_size // args.train_batch_size
    if args.output is None:
        args.output = f"outputs/exp008_off_policy/{args.variant}"


def run_name(args: argparse.Namespace) -> str:
    name = f"{args.variant}-{args.backend}-lr{args.lr:g}-seed{args.seed}"
    if args.resume:
        name += f"-resume{args.resume_from_step}"
    return name


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="offpolicy_clip")
    parser.add_argument("--backend", choices=("vllm", "hf"), default="vllm")
    parser.add_argument("--model", default="allenai/OLMo-2-0425-1B")
    parser.add_argument("--prompt", default="cs336_alignment/prompts/r1_zero.prompt")
    parser.add_argument("--train-file", default="data/gsm8k/train.jsonl")
    parser.add_argument("--val-file", default="data/gsm8k/test.jsonl")
    parser.add_argument("--output", help="输出父目录，自动在下面建立 seed_N。")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=200, help="目标采样总轮数，不含初始验证。")
    parser.add_argument("--n-train", type=int, default=6400)
    parser.add_argument("--n-val", type=int, default=1024)
    parser.add_argument(
        "--rollout-batch-size", "--batch-size", type=int, default=256,
        help="一轮采样的回答总数。兼容 EXP-007 的 --batch-size 参数。",
    )
    parser.add_argument("--train-batch-size", type=int, default=8, help="每次参数更新的回答数。")
    parser.add_argument("--group-size", type=int, default=8, help="同一道题生成的回答数。")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--cliprange", type=float, help="仅 GRPO 和 GSPO 使用，省略时按算法选择。")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--generation-batch", type=int, help="推理后端一次接收的 Prompt 数。")
    parser.add_argument("--eval-every", type=int, default=10, help="每 N 轮验证一次。")
    parser.add_argument("--log-every", type=int, default=40, help="每 N 轮保存一次训练回答。")
    parser.add_argument("--review-at", type=int, default=0, help="在第 N 轮验证后暂停，0 关闭。")
    parser.add_argument("--swanlab", action="store_true")
    parser.add_argument("--save-every", type=int, default=0, help="每 N 轮及末轮滚动保存，0 关闭。")
    parser.add_argument("--recovery-only", action="store_true",
                        help="仅作中断保护，正常完成后清理本次产生的临时断点。")
    parser.add_argument("--resume", metavar="PATH", help="从指定的 EXP-008 last.pt 继续训练。")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="检查配置、数据、接口和分组，不加载模型。")
    modes.add_argument("--self-test", action="store_true", help="CPU 合成数据验证四种方法，无需下载模型。")
    args = parser.parse_args(argv)
    if args.generation_batch is None:
        args.generation_batch = 256 if args.backend == "vllm" else 8

    if not 0 <= args.seed < 2**31:
        parser.error("seed 必须在 [0, 2**31) 内。")
    if min(args.steps, args.n_train, args.n_val, args.rollout_batch_size,
           args.train_batch_size, args.grad_accum, args.generation_batch,
           args.max_tokens, args.eval_every, args.log_every) <= 0:
        parser.error("步数、样本数、批次大小和间隔必须为正。")
    if args.group_size < 2 or args.train_batch_size % args.group_size:
        parser.error("每次更新必须包含完整题组，group_size 至少为 2 且整除 train_batch_size。")
    if args.rollout_batch_size % args.train_batch_size:
        parser.error("train_batch_size 必须整除 rollout_batch_size。")
    if args.train_batch_size % args.grad_accum:
        parser.error("grad_accum 必须整除 train_batch_size。")
    if args.n_train < args.rollout_batch_size // args.group_size:
        parser.error("训练题数不足以组成一轮采样。")
    if not all(math.isfinite(v) and v > 0 for v in (args.lr, args.max_grad_norm)):
        parser.error("学习率和梯度范数上限必须为正且有限。")
    if args.temperature != 1.0 or args.top_p != 1.0:
        parser.error("本实验复算原始策略的 log_probs，需要 temperature=1、top_p=1。")
    if args.cliprange is not None:
        if VARIANTS[args.variant][1] is None:
            parser.error("naive 和 noclip 不使用 --cliprange。")
        if not math.isfinite(args.cliprange) or args.cliprange < 0:
            parser.error("--cliprange 必须非负且有限。")
    if args.save_every < 0 or (args.recovery_only and args.save_every == 0):
        parser.error("--save-every 不能为负，使用 --recovery-only 时必须大于 0。")
    if args.review_at and not (0 < args.review_at < args.steps and (args.check or sys.stdin.isatty())):
        parser.error("--review-at 需要交互式终端，且必须小于总轮数。")
    configure_variant(args)
    return args


# ============================================================
# 2. 加载数据集及构造训练样本
# ============================================================

# 定义样本类型
# 每条样本依次包含：
# (原始问题, 格式化 (template.format) 后的 Prompt, 最终标准答案)
Example = tuple[str, str, str]


def load_data(
        path: str,
        template: str,
        n: int,
) -> list[Example]:
    """
    加载 GSM8K 数据集，并构造模型使用的 Prompt。

    参数：
        path：JSONL 数据文件路径。
        template：Prompt 模板。
        n：需要加载的问题数量。

    返回：
        包含 n 个样本的列表。
        每个样本为 (question, prompt, ground_truth)。
    """

    # 复用 Part 3 已实现的数据加载函数
    # 该函数已经提取了 #### 后的最终标准答案
    from scripts.evaluate_prompting_baselines import load_dataset

    examples = load_dataset(
        path=Path(path),
        limit=n,
    )

    # 检查实际加载的数据量
    if len(examples) != n:
        raise ValueError(
            f"{path} 仅有 {len(examples)} 条有效样本，需要 {n} 条。"
        )

    # 将问题填入 Prompt 模板
    return [
        (
            row["question"],
            # Python 字符串的格式化方法：将模板中的占位符 {question} 替换为 row["question"] 的值，返回一个新字符串
            template.format(question=row["question"]),
            row["ground_truth"],
        )
        for row in examples
    ]


def append_json(
        path: Path,
        row: dict,
) -> None:
    """
    将一条实验记录追加到 JSONL 文件中。
    每条记录独占一行。
    """

    with path.open("a", encoding="utf-8") as f: # 以追加模式打开文件
        f.write(
            json.dumps(
                row,
                ensure_ascii=False,
                allow_nan=False
            ) + "\n"
        )


def expand_groups(
        rows: list[Example],
        group_size: int,
) -> list[Example]:
    """
    将每个样本连续重复 group_size 次，
    使 Prompt 和 Ground Truth 与生成的回答一一对应。

    例如：
        rows = [A, B]
        group_size = 3

        返回 [A, A, A, B, B, B]
    """

    return [
        row
        for row in rows
        for _ in range(group_size)
    ]


# ============================================================
# 3. 生成 Rollouts
# ============================================================

def sampling_params(
        args: argparse.Namespace,
        n: int,
        step: int,
) -> dict:
    """
    构造 vLLM 使用的采样参数。

    参数：
        args：命令行参数。
        n：每个 Prompt 生成的回答数量。
        step：用于构造采样随机种子的训练步数。

    训练时 n = group_size。
    验证时 n = 1。
    """

    return {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,

        # 每道题生成 n 个回答
        "n": n,

        # 为不同训练步骤设置不同的采样随机种子
        "seed": args.seed * 1_000_000 + step * args.group_size,

        # 当模型生成完整答案标签时停止生成
        "stop": ["</answer>"],

        # 保留停止字符串，确保奖励函数能够识别答案
        "include_stop_str_in_output": True,
    }


def generate_hf(
        model,
        tokenizer,
        prompts,
        args,
):
    """
    单卡训练的备选生成方案。

    使用 Hugging Face 模型直接生成回答，
    无需额外启动 vLLM Server 和同步模型权重。
    """

    import torch

    texts = []
    lengths = []

    # 保存 Tokenizer 原来的 Padding 方向
    old_side = tokenizer.padding_side

    # Decoder-only 模型批量生成时采用左侧 Padding
    tokenizer.padding_side = "left"

    try:
        # 推理阶段无需构建梯度计算图
        with torch.inference_mode():

            # 将输入划分成多个推理 Batch
            for start in range(
                0,
                len(prompts),
                args.generation_batch,
            ):

                # 对当前 Batch 进行分词
                inputs = tokenizer(
                    prompts[start:start + args.generation_batch],
                    padding=True,
                    add_special_tokens=False,
                    return_tensors="pt",
                ).to("cuda:0")

                # 自回归生成回答
                ids = model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=0,
                    max_new_tokens=args.max_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                    stop_strings=["</answer>"],
                    tokenizer=tokenizer,
                    use_cache=True,
                    return_dict_in_generate=False,
                )

                # 以下：清洗模型生成的 Token，提取完整的回答文本，方便后续计算 Reward
                # model.generate 返回 Prompt 和新生成的 Token
                # 因此需要移除原始 Prompt
                new_ids = ids[:, inputs["input_ids"].shape[1]:]

                for seq in new_ids.tolist():

                    # 移除 EOS 及其后的内容
                    if tokenizer.eos_token_id in seq:
                        seq = seq[:seq.index(tokenizer.eos_token_id)]

                    # 移除末尾的 Padding Token
                    while seq and seq[-1] == tokenizer.pad_token_id:
                        seq.pop()

                    # 将 Token IDs 解码为文本
                    text = tokenizer.decode(
                        seq,
                        skip_special_tokens=True,
                    )

                    # 保留完整的 </answer> 标签
                    before, stop, _ = text.partition("</answer>")

                    texts.append(before + stop)
                    lengths.append(len(seq))

    finally:
        # 恢复 Tokenizer 原来的 Padding 方向
        tokenizer.padding_side = old_side

    return texts, lengths


def generate(
        model,
        tokenizer,
        server,
        questions: list[Example],
        args: argparse.Namespace,
        *,
        n: int,
        step: int,
) -> tuple[list[Example], list[str], list[int]]:
    """
    使用当前策略生成 Rollouts。

    参数：
        model：Hugging Face 模型。
        tokenizer：分词器。
        server：vLLM Server，单卡 HF 模式下为 None。
        questions：当前 Batch 的原始问题样本。
        args：命令行参数。
        n：每个问题生成的回答数量。
        step：当前采样步骤。

    返回：
        rows：与回答一一对应的展开后样本。
        texts：模型生成的回答文本。
        lengths：每个回答包含的 Token 数量。
    """

    # 1. 将问题和标准答案连续重复 n 次
    # Shape: B -> B * n
    rows = expand_groups(questions, n)

    # 2. 单卡 HF 推理
    if server is None:

        # HF 路径下每条输入生成一次回答
        # 因此需要传入已经重复展开的 Prompt
        texts, lengths = generate_hf(
            model,
            tokenizer,
            [r[1] for r in rows],
            args,
        )

    # 3. 双卡 vLLM 推理
    else:

        # 向 vLLM 提交原始的 B 个 Prompt
        # 通过采样参数 n 控制每个 Prompt 生成的回答数量
        completions = server.generate_completions(
            prompts=[r[1] for r in questions],
            sampling_params=sampling_params(args, n, step),
            batch_size=args.generation_batch,
        )

        # 提取回答文本及实际生成的 Token 数量
        texts = [c.text for c in completions]

        lengths = [
            len(c.token_ids)
            for c in completions
        ]

    # 4. 检查生成数量，防止样本与回答发生错位
    if (
        len(texts) != len(rows)
        or len(lengths) != len(rows)
    ):
        raise RuntimeError(
            f"期望 {len(rows)} 个回答, "
            f"实际得到 {len(texts)} 个。"
        )

    return rows, texts, lengths


# ============================================================
# 4. 保存生成样例及验证模型
# ============================================================

def record_samples(
        out,
        step,
        split,
        rows,
        texts,
        lengths,
        score,
        count,
):
    """
    保存指定数量的模型回答及其奖励，
    便于观察训练过程中模型回答的变化。
    """

    for i in range(min(count, len(rows))):

        # 提取原始问题及标准答案
        question, _, truth = rows[i]

        # 对模型生成的回答进行评分
        result = score(texts[i], truth)

        # 将当前回答及相关信息追加至 JSONL 文件
        append_json(
            out / "rollouts.jsonl",
            {
                "split": split,
                "step": step,
                "index": i,
                "question": question,
                "ground_truth": truth,
                "response": texts[i],
                "tokens": lengths[i],
                "reward": float(result["reward"]),
                "format_reward": float(result["format_reward"]),
                "answer_reward": float(result["answer_reward"]),
            },
        )


def evaluate(
        model,
        tokenizer,
        server,
        val,
        args,
        out,
        step,
        score,
) -> dict[str, float]:
    """
    在固定验证集上生成回答并计算评价指标。

    验证阶段每道题只生成一个回答，
    不进行梯度计算和模型参数更新。
    """

    from cs336_alignment.grpo import compute_rollout_rewards

    # 1. 在验证集上生成回答
    # vLLM 验证使用固定的采样种子，便于跨训练步骤比较
    rows, texts, lengths = generate(
        model,
        tokenizer,
        server,
        val,
        args,
        n=1,
        step=0,
    )

    # 2. 复用之前实现的奖励计算函数
    _, stats = compute_rollout_rewards(
        reward_fn=score,
        rollout_responses=texts,
        repeated_ground_truths=[
            row[2] for row in rows
        ],
    )

    # 3. 保存验证集前 5 个问题的生成回答
    # 便于比较相同问题在不同训练阶段的回答
    record_samples(
        out,
        step,
        "val",
        rows,
        texts,
        lengths,
        score,
        5,
    )

    # 4. 返回验证集评价指标
    return {
        "val/reward": float(stats["mean_reward"]),
        "val/format_reward": float(stats["mean_format_reward"]),
        "val/response_length": sum(lengths) / len(lengths),
        "val/accuracy": float(stats["mean_answer_reward"]),
    }


# ============================================================
# 5. 初始化 vLLM Server
# ============================================================

def build_server(args: argparse.Namespace):
    """
    创建 vLLM Server 实例，
    为推理进程分配可用端口和第二张可见 GPU。
    """

    from cs336_alignment.vllm_utils import VLLMServer

    # 1. 自动选取空闲端口
    # 避免与已有服务发生端口冲突
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    # 2. 获取当前进程可见的 GPU 编号
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")

    # 默认使用 GPU 1 进行推理
    gpu = 1

    if visible:

        # 例如 CUDA_VISIBLE_DEVICES="2,3"
        # 对应训练 GPU 2、推理 GPU 3
        devices = [
            entry.strip()
            for entry in visible.split(",")
        ]

        if (
            len(devices) < 2
            or devices[0] == devices[1]
            or not devices[1].isdigit()
        ):
            raise ValueError(
                "双卡模式请使用两个不同的数字 GPU 编号。"
            )

        gpu = int(devices[1])

    # 3. 创建 vLLM Server 实例
    return VLLMServer(
        model_id=args.model,
        gpu=gpu,
        port=port,
        seed=args.seed,
        gpu_memory_utilization=0.7,  # 为模型权重同步预留显存
    )


# ============================================================
# 6. 从一个 Rollout 执行多次独立更新
# ============================================================

def batch_slices(rows, texts, args):
    """按连续题组切分，保证同题回答、标准答案和旧概率使用同一组索引。"""
    if len(rows) != len(texts) or len(rows) != args.rollout_batch_size:
        raise ValueError("Rollout 长度与预期批次大小不一致。")
    g = args.group_size
    for start in range(0, len(rows), g):
        if any(row != rows[start] for row in rows[start:start + g]):
            raise ValueError(f"从第 {start} 行开始的题组被拆散。")
    n = args.train_batch_size
    return [slice(i, i + n) for i in range(0, len(rows), n)]


def cache_old_log_probs(model, tokenizer, rows, texts, slices):
    """使用刚刚采样时的训练端权重复算全部旧概率，所有前向都早于第一次更新。"""
    import torch
    from cs336_alignment.grpo import tokenize_prompt_and_output, get_response_log_probs

    device = next(model.parameters()).device
    model.eval()
    result = []
    # eval 控制 dropout 等层，no_grad 关闭自动求导。无需额外复制一个 1B 模型。
    with torch.no_grad():
        for part in slices:
            # 和 grpo_train_step 完全相同的分词、右填充和标签移位。
            batch = tokenize_prompt_and_output(
                prompt_strs=[r[1] for r in rows[part]],
                output_strs=texts[part],
                tokenizer=tokenizer,
            )
            log_probs = get_response_log_probs(
                model=model,
                input_ids=batch["input_ids"].to(device),
                labels=batch["labels"].to(device),
                return_token_entropy=False,
            )["log_probs"]
            # 仅保留每个目标 Token 的 log p，形状 (8, T_i)，各组 T_i 可以不同。
            if log_probs.shape != batch["labels"].shape:
                raise RuntimeError("旧策略概率与移位后的 labels 形状不一致。")
            result.append(log_probs.detach().float())
        if not torch.stack([torch.isfinite(x).all() for x in result]).all().item():
            raise FloatingPointError("旧策略 log_probs 含 NaN 或 Inf，未执行本轮更新。")
    return result


def entropy_token_count(tokenizer, rows, texts, score, args):
    """无裁剪时 grpo_train_step 没有返回 clip_total，按同一零优势过滤规则复原分母。"""
    import torch
    from cs336_alignment.grpo import compute_group_normalized_rewards

    rewards = torch.tensor(
        [score(text, row[2])["reward"] for text, row in zip(texts, rows, strict=True)],
        dtype=torch.float32,
    )
    adv, _ = compute_group_normalized_rewards(
        raw_rewards=rewards, group_size=args.group_size, baseline=args.baseline,
        advantage_eps=args.advantage_eps, advantage_normalizer=args.advantage_normalizer,
    )
    # r1_zero 的 Prompt 非空，移位后每个回答 Token 都有对应 label。
    return sum(
        len(tokenizer.encode(text, add_special_tokens=False))
        for text, keep in zip(texts, (adv != 0).reshape(-1).tolist(), strict=True) if keep
    )


def summarize_updates(updates: list[dict]) -> dict:
    """对等大的训练批次求均值，熵和 clip fraction 按有效回答 Token 加权。"""
    n = len(updates)
    totals = {}
    for key in ("loss", "reward", "format_reward", "grad_norm", "zero_std_fraction"):
        totals[f"train/{key}"] = math.fsum(u[key] for u in updates) / n
    totals["train/grad_norm_max"] = max(u["grad_norm"] for u in updates)
    totals["train/optimizer_step"] = updates[-1]["optimizer_step"]
    totals["train/updates_per_rollout"] = n
    tokens = sum(u["active_tokens"] for u in updates)
    totals["train/active_tokens"] = tokens
    # 与已有训练日志兼容，全零优势轮的熵用 0 占位，可通过 active_tokens 筛除。
    totals["train/token_entropy"] = (
        math.fsum(u["token_entropy"] * u["active_tokens"] for u in updates) / max(tokens, 1)
    )
    if "clip_total" in updates[0]:
        count = sum(u["clip_count"] for u in updates)
        total = sum(u["clip_total"] for u in updates)
        totals.update({"train/clip_count": count, "train/clip_total": total})
        # 空分母时保留计数、略去比例。GSPO 的判据按序列应用，统计单位仍为 Token。
        if total:
            totals["train/clip_fraction"] = count / total
    return totals


def train_one_rollout(model, tokenizer, optimizer, rows, texts, score, args, step):
    """只训练已生成的这批回答。返回一份汇总和每次 AdamW 更新的明细。"""
    from functools import lru_cache
    from cs336_alignment.grpo import grpo_train_step

    parts = batch_slices(rows, texts, args)
    method = args.importance_reweighting_method
    # 阶段 A。全部旧概率计算完成之后才允许任何 optimizer.step()。
    t0 = perf_counter()
    if method == "none":
        old_by_batch = [None] * len(parts)
    else:
        old_by_batch = cache_old_log_probs(model, tokenizer, rows, texts, parts)
    cache_seconds = perf_counter() - t0

    # 阶段 B。每次传入一个完整训练批次，不提前过滤零优势回答。
    # score 只依赖回答和标准答案，缓存限定为当前一轮，统计熵分母时可复用。
    cached_score = lru_cache(maxsize=len(rows))(score)
    model.train()
    updates = []
    t1 = perf_counter()
    # 逐个训练批次更新模型
    for j, (part, old) in enumerate(zip(parts, old_by_batch, strict=True), start=1):
        batch_rows, batch_texts = rows[part], texts[part]
        loss, meta = grpo_train_step(
            model=model,
            tokenizer=tokenizer,
            optimizer=optimizer,
            gradient_accumulation_steps=args.grad_accum,
            max_grad_norm=args.max_grad_norm,
            reward_fn=cached_score,
            repeated_prompts=[r[1] for r in batch_rows],
            rollout_responses=batch_texts,
            repeated_ground_truths=[r[2] for r in batch_rows],
            group_size=args.group_size,
            baseline=args.baseline,
            advantage_eps=args.advantage_eps,
            advantage_normalizer=args.advantage_normalizer,
            importance_reweighting_method=method,
            old_log_probs=old,
            cliprange=args.cliprange,
            loss_normalization=args.loss_normalization,
            normalization_constant=args.normalization_constant,
        )
        # grpo_train_step 内部已完成裁剪、optimizer.step 和清空梯度。
        # 即使整组优势为 0，依旧保留它对 AdamW 动量和步数的影响。
        record = {
            "step": step,
            "inner_step": j,
            "optimizer_step": (step - 1) * len(parts) + j,
            "loss": float(loss),
            "grad_norm": float(meta["grad_norm"]),
            "token_entropy": float(meta["token_entropy"]),
            "reward": float(meta["mean_reward"]),
            "format_reward": float(meta["mean_format_reward"]),
            "zero_std_fraction": float(meta["zero_std_fraction"]),
        }
        if method in ("grpo", "gspo"):
            count, total = int(meta["clip_count"]), int(meta["clip_total"])
            if not 0 <= count <= total:
                raise ValueError(f"异常裁剪计数 {count}/{total}")
            record.update(clip_count=count, clip_total=total, active_tokens=total)
            if total:
                record["clip_fraction"] = count / total
        else:
            record["active_tokens"] = entropy_token_count(
                tokenizer, batch_rows, batch_texts, cached_score, args,
            )
        if not all(math.isfinite(v) for v in record.values()):
            raise FloatingPointError(f"第 {step} 轮第 {j} 次更新出现非有限值，停止训练。{record}")
        updates.append(record)

    metrics = summarize_updates(updates)
    metrics["time/old_log_probs_seconds"] = cache_seconds
    metrics["time/updates_seconds"] = perf_counter() - t1
    return metrics, updates


# ============================================================
# 7. 按完整采样轮保存与恢复，断点只包括训练端及日志。
# ============================================================

LOG_FILES = ("metrics.jsonl", "rollouts.jsonl", "updates.jsonl")


def checkpoint_config(args: argparse.Namespace) -> dict:
    """只允许更改目标总步数、输出位置、日志服务及断点相关选项。"""
    runtime = {
        "steps", "output", "swanlab", "check", "self_test", "review_at", "save_every",
        "recovery_only", "resume", "resume_from_step",
    }
    return {k: v for k, v in vars(args).items() if k not in runtime}


def should_save(args, step: int) -> bool:
    """故障恢复模式跳过末步，人工暂停前优先保存。"""
    return (
        args.save_every > 0
        and step > 0
        and (step % args.save_every == 0 or step in (args.steps, args.review_at))
        and not (args.recovery_only and step == args.steps)
    )


def check_resume_space(args, out: Path, first_step: int) -> None:
    """旧断点保持不变，新目录内滚动保存最多另外需要两份空间。"""
    if not args.resume or not args.save_every:
        return
    copies = 0
    for step in range(first_step, args.steps + 1):
        if should_save(args, step):
            copies += 1
        if copies == 2:
            break
    if copies:
        parent = next(p for p in (out, *out.parents) if p.is_dir())
        free = shutil.disk_usage(parent).free
        needed = copies * Path(args.resume).stat().st_size + 256 * 1024**2
        if free < needed:
            raise OSError(
                f"保留原断点并续训预计还需 {needed / 1024**3:.2f} GiB，"
                f"当前剩余 {free / 1024**3:.2f} GiB。"
                "请换用空间更大的输出磁盘，或指定 --save-every 0 仅恢复、不再保存。"
            )


def save_checkpoint(out, args, step, model, optimizer, order, cursor, rng):
    """在当前步的训练与验证日志落盘后，用新断点原子替换同目录中的上一份。"""
    import torch

    state = {
        "version": "exp008-v1",
        "optimizer_step": step * args.updates_per_rollout,
        "config": checkpoint_config(args),
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "order": order,
        "cursor": cursor,
        "shuffle_rng": rng.getstate(),
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(0),
        # 保存断点时的日志前缀，恢复时无需截断旧实验，也不会混入断点后的记录。
        "logs": {name: (out / name).read_text(encoding="utf-8") for name in LOG_FILES},
    }

    # 临时文件与上一份断点会同时存在，先估算本次新写入需要的空间。
    tensors = list(state["model"].values())
    for slot in state["optimizer"]["state"].values():
        tensors.extend(slot.values())
    size = sum(t.numel() * t.element_size() for t in tensors if torch.is_tensor(t))
    free = shutil.disk_usage(out).free
    if free < size + 256 * 1024**2:
        raise OSError(
            f"断点预计需要 {size / 1024**3:.2f} GiB，剩余 {free / 1024**3:.2f} GiB。"
            "请腾出空间，或关闭保存。之前的断点不受影响。"
        )

    target = out / "last.pt"
    with tempfile.NamedTemporaryFile(dir=out, prefix=".last-", suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"已保存断点 step={step}，路径 {target}", flush=True)


def read_checkpoint(args: argparse.Namespace) -> dict:
    """先在 CPU 核对配置和进度，避免错误恢复到另一组实验。"""
    import torch

    state = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)
    if state.get("version") != "exp008-v1":
        raise ValueError("请选择 EXP-008 的完整断点。")
    old = state["config"]
    new = checkpoint_config(args)
    if old != new:
        keys = sorted(
            k for k in old.keys() | new.keys()
            if k not in old or k not in new or old[k] != new[k]
        )
        raise ValueError(f"断点与当前训练配置不一致：{keys}")

    step = state["step"]
    if not 0 < step < args.steps:
        raise ValueError(f"断点在第 {step} 步，--steps 必须是更大的目标总步数。")
    if args.review_at and args.review_at <= step:
        raise ValueError("--review-at 必须在恢复点之后，或设为 0。")

    batch = args.rollout_batch_size // args.group_size
    per_epoch = args.n_train // batch
    expected_cursor = ((step - 1) % per_epoch + 1) * batch
    if state["cursor"] != expected_cursor or sorted(state["order"]) != list(range(args.n_train)):
        raise ValueError("断点中的训练样本顺序或游标无效。")
    n = args.updates_per_rollout
    if state.get("optimizer_step") != step * n:
        raise ValueError("断点中的参数更新次数不正确。")
    metrics = [json.loads(line) for line in state["logs"]["metrics.jsonl"].splitlines()]
    if len(metrics) != step + 1 or any(
        row["step"] != i or row["train/optimizer_step"] != i * n
        for i, row in enumerate(metrics)
    ):
        raise ValueError("断点中的采样轮次或参数更新计数缺失、重复。")
    lines = state["logs"]["updates.jsonl"].splitlines()
    if len(lines) != step * n:
        raise ValueError("断点中 updates.jsonl 行数错误。")
    for i, line in enumerate(lines):
        u = json.loads(line)
        if (u["step"], u["inner_step"], u["optimizer_step"]) != (i // n + 1, i % n + 1, i + 1):
            raise ValueError("断点中 updates.jsonl 的更新顺序错误。")
    return state


def restore_rng(state, rng):
    """在模型、优化器和 vLLM 完成初始化与同步之后恢复训练端随机状态。"""
    import torch

    rng.setstate(state["shuffle_rng"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"], device=0)


# ============================================================
# 8. 主训练循环
# ============================================================

def train(args: argparse.Namespace) -> None:
    """
    每次采样后分批更新，外层以 Rollout 为单位验证、记录、保存和恢复。
    """

    import torch

    from cs336_alignment.checkpoint import get_model_and_tokenizer
    from cs336_alignment.grpo import grpo_train_step, compute_policy_gradient_loss
    from scripts.evaluate_prompting_baselines import PROMPT_CONFIGS

    # --------------------------------------------------------
    # 8.1 加载奖励函数、Prompt 模板及数据集
    # --------------------------------------------------------

    required_args = {"importance_reweighting_method", "old_log_probs", "cliprange"}
    if not required_args.issubset(inspect.signature(grpo_train_step).parameters):
        raise RuntimeError("请先同步支持 Off-policy 的 cs336_alignment/grpo.py。")

    # 部分旧版签名中已有这些参数，函数体却只支持 on-policy。
    # 在启动 vLLM 前用 CPU 标量探测实际需要的裁剪与统计接口。
    if args.importance_reweighting_method != "none":
        probe = torch.full((1, 2), -1.0, device="cpu")
        probe_loss, probe_meta = compute_policy_gradient_loss(
            raw_rewards_or_advantages=torch.ones(1, device="cpu"),
            policy_log_probs=probe,
            importance_reweighting_method=args.importance_reweighting_method,
            old_log_probs=probe.clone(),
            cliprange=args.cliprange,
            response_mask=torch.tensor([[False, True]], device="cpu"),
        )
        if probe_loss.shape != probe.shape or not torch.allclose(probe_loss, -torch.ones_like(probe)):
            raise RuntimeError("旧策略与当前策略相同时，单位优势的损失应为 -1。")
        if args.cliprange is not None and (
            int(probe_meta["clip_count"]) != 0 or int(probe_meta["clip_total"]) != 1
        ):
            raise RuntimeError("请检查 grpo.py 的裁剪统计或掩码。")

    # 复用 Part 3 的 r1_zero 奖励函数
    score = PROMPT_CONFIGS["r1_zero"]["reward_fn"]

    # 读取官方 Prompt 模板
    template = Path(args.prompt).read_text(
        encoding="utf-8"
    )

    # 检查 Prompt 模板是否包含问题占位符
    if "{question}" not in template:
        raise ValueError(
            "模板必须包含 {question} 占位符。"
        )

    # 加载训练集和验证集
    data = load_data(
        args.train_file,
        template,
        args.n_train,
    )

    val = load_data(
        args.val_file,
        template,
        args.n_val,
    )

    # 每个 Rollout 需要抽取的原始问题数量
    # 256 / 8 = 32
    prompts_per_step = args.rollout_batch_size // args.group_size

    # 指纹随配置一起记录。相同路径下的数据或模板被替换时，拒绝继续旧实验。
    args.input_sha256 = {
        key: hashlib.sha256(Path(getattr(args, key)).read_bytes()).hexdigest()
        for key in ("train_file", "val_file", "prompt")
    }
    # 防止服务器端误用旧实现，保存训练核心文件指纹供本地对照。
    core_path = Path(inspect.getfile(grpo_train_step))
    args.input_sha256["grpo.py"] = hashlib.sha256(core_path.read_bytes()).hexdigest()
    state = read_checkpoint(args) if args.resume else None
    args.resume_from_step = state["step"] if state is not None else 0
    first_step = args.resume_from_step + 1 if state is not None else 0
    out = Path(args.output) / f"seed_{args.seed}"
    checkpoint = out / "last.pt"
    check_resume_space(args, out, first_step)

    print(
        f"{run_name(args)} | baseline={args.baseline} "
        f"advantage_normalizer={args.advantage_normalizer} "
        f"loss_normalization={args.loss_normalization} "
        f"cliprange={args.cliprange} "
        f"importance_reweighting_method={args.importance_reweighting_method}"
    )
    print(f"输出目录 {out}，本次执行第 {first_step} 至 {args.steps} 步。")

    print(f"grpo.py SHA256 = {args.input_sha256['grpo.py']}")
    print(
        f"采样 {args.rollout_batch_size} 条 / 每次训练 {args.train_batch_size} 条 = "
        f"每轮更新 {args.updates_per_rollout} 次，目标总计 {args.steps * args.updates_per_rollout} 次。"
    )

    # 在索引上做同样的 shuffle，便于保存和恢复跨轮次的顺序。
    rng = random.Random(args.seed)
    if state is None:
        order = list(range(len(data)))
        rng.shuffle(order)
        cursor = 0
    else:
        order = state["order"]
        cursor = state["cursor"]
        rng.setstate(state["shuffle_rng"])

    # --------------------------------------------------------
    # 8.2 本地检查模式
    # --------------------------------------------------------

    if args.check:

        # 预览下一批，不启动模型。续训跨过一轮结束时也要重新打乱。
        if cursor + prompts_per_step > len(order):
            rng.shuffle(order)
            cursor = 0
        questions = [data[i] for i in order[cursor:cursor + prompts_per_step]]
        group = expand_groups(questions, args.group_size)
        params = sampling_params(args, args.group_size, max(1, first_step))

        if (
            len(group) != args.rollout_batch_size
            or group[::args.group_size] != questions
        ):
            raise RuntimeError(
                "Prompt 与标准答案展开顺序不正确。"
            )

        preview = batch_slices(group, [""] * len(group), args)
        if len(preview) != args.updates_per_rollout:
            raise RuntimeError("切分后的更新次数不符合配置。")
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"{out} 已有记录，请指定空的输出目录。")
        print(f"训练题数 {len(data)}，验证题数 {len(val)}。")

        print(
            f"每步 {prompts_per_step} 道题 × "
            f"{params['n']} 条回答 = {len(group)} 条。"
        )

        print(
            f"梯度累积 {args.grad_accum} 次。"
            f"下一训练步采样配置：{params}"
        )

        print(
            "模块导入、数据读取和分组检查通过。"
            "未启动 GPU、vLLM 或 SwanLab。"
        )

        return

    # --------------------------------------------------------
    # 8.3 检查 GPU 数量并设置随机种子
    # --------------------------------------------------------

    # vLLM 模式需要两张 GPU，HF 模式需要一张 GPU
    required = 2 if args.backend == "vllm" else 1

    if torch.cuda.device_count() < required:
        raise RuntimeError(
            f"{args.backend} 需要 {required} 张可见 GPU。"
            "单卡请使用 --backend hf。"
        )

    # 设置 Python 和 PyTorch 的随机种子
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # --------------------------------------------------------
    # 8.4 初始化实验结果目录
    # --------------------------------------------------------

    # 恢复时也写入新目录，避免覆盖旧实验或把中断后的部分日志拼入新结果。

    # 防止覆盖已有实验记录
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(
            f"{out} 已有记录，请另选 --output。"
        )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 独占创建，防止两个同名任务同时写入。
    with (out / "config.json").open("x", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    # 保存当前实验实际使用的 Prompt 模板
    (out / "prompt.txt").write_text(
        template,
        encoding="utf-8",
    )

    previous_elapsed = 0.0
    previous_work = 0.0
    if state is not None:
        last_metric = json.loads(state["logs"]["metrics.jsonl"].splitlines()[-1])
        previous_elapsed = last_metric["time/elapsed_seconds"]
        previous_work = last_metric["time/work_seconds"]
        for name in LOG_FILES:
            (out / name).write_text(state["logs"][name], encoding="utf-8")

    server = None
    tracker = None
    saved_step = None

    try:

        # ----------------------------------------------------
        # 8.5 初始化 SwanLab
        # ----------------------------------------------------

        if args.swanlab:

            import swanlab

            swanlab.init(
                project="CS336-A5",
                experiment_name=run_name(args),
                config=vars(args),
            )

            tracker = swanlab

        # ----------------------------------------------------
        # 8.6 初始化 vLLM Server
        # ----------------------------------------------------

        if args.backend == "vllm":

            server = build_server(args)

            # 启动推理服务器并等待模型加载完成
            server.start()

        # ----------------------------------------------------
        # 8.7 加载训练模型及 Tokenizer
        # ----------------------------------------------------

        model, tokenizer = get_model_and_tokenizer(
            model_id_or_dir=args.model,
            device="cuda:0",
        )

        # 如果 Tokenizer 没有定义 Padding Token，
        # 则使用 EOS Token 作为 Padding Token
        if tokenizer.pad_token_id is None:

            if tokenizer.eos_token_id is None:
                raise ValueError(
                    "分词器缺少 PAD 和 EOS。"
                )

            tokenizer.pad_token = tokenizer.eos_token

        # 训练阶段无需保存自回归生成使用的 KV Cache
        model.config.use_cache = False

        # 启用梯度检查点，以额外计算时间换取显存
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

        # ----------------------------------------------------
        # 8.8 初始化 AdamW 优化器
        # ----------------------------------------------------

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            betas=(0.9, 0.95),
            weight_decay=0.0,
        )

        # 加载后再同步到 vLLM，确保下一批回答由恢复后的策略生成。
        if state is not None:
            model.load_state_dict(state["model"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
        model.eval()

        # ----------------------------------------------------
        # 8.9 初始化权重同步通信组
        # ----------------------------------------------------

        if server is not None:

            # 在训练 GPU 和推理 GPU 之间建立 NCCL 通信组
            server.init_weight_sync(
                policy_device="cuda:0"
            )

            # 将训练模型的当前权重同步到 vLLM 推理模型中，保证两者使用相同的模型参数
            # 首次同步模型权重
            server.sync_policy_weights(model)

        # ----------------------------------------------------
        # 8.10 执行 GRPO 训练循环
        # ----------------------------------------------------

        if state is not None:
            restore_rng(state, rng)
            del state

        # elapsed 包括验证和日志开销，从首次验证开始计时，排除初始化和人工暂停。
        # work 累计生成、旧概率、训练和权重同步的用时，排除验证及日志 I/O。
        torch.cuda.synchronize(0)
        start_time = perf_counter()
        work_seconds = previous_work
        for step in range(first_step, args.steps + 1):
            model.eval()
            metrics = {"train/optimizer_step": step * args.updates_per_rollout}

            if step > 0:
                # 8.10.1 训练集游标按题目移动一次，内层 32 次更新不再取新题。
                if cursor + prompts_per_step > len(data):
                    rng.shuffle(order)
                    cursor = 0
                questions = [data[i] for i in order[cursor:cursor + prompts_per_step]]
                cursor += prompts_per_step

                # 8.10.2 一次采样得到所有回答。与 EXP-007 共用随机种子规则。
                t0 = perf_counter()
                rows, texts, lengths = generate(
                    model, tokenizer, server, questions, args, n=args.group_size, step=step,
                )
                rollout_seconds = perf_counter() - t0
                if step == 1 or step % args.log_every == 0 or step == args.steps:
                    record_samples(out, step, "train", rows, texts, lengths, score, len(rows))

                # 8.10.3 冻结整轮旧概率，再进行独立更新。这里无需额外的 optimizer.step()。
                t1 = perf_counter()
                training, updates = train_one_rollout(
                    model, tokenizer, optimizer, rows, texts, score, args, step,
                )
                torch.cuda.synchronize(0)
                train_seconds = perf_counter() - t1
                metrics.update(training)

                # 8.10.4 整轮结束后同步一次。随后验证和下一轮采样都使用最新参数。
                t2 = perf_counter()
                model.eval()
                if server is not None:
                    server.sync_policy_weights(model)
                torch.cuda.synchronize(0)
                sync_seconds = perf_counter() - t2
                work_seconds += rollout_seconds + train_seconds + sync_seconds
                metrics.update({
                    "time/rollout_seconds": rollout_seconds,
                    "time/train_seconds": train_seconds,
                    "time/sync_seconds": sync_seconds,
                })
                with (out / "updates.jsonl").open("a", encoding="utf-8") as f:
                    for record in updates:
                        f.write(json.dumps(record, allow_nan=False) + "\n")

            # 8.10.5 Step 0 只验证，之后按采样轮数对齐已有 On-policy 基线。
            if step % args.eval_every == 0 or step in (args.steps, args.review_at):
                t3 = perf_counter()
                metrics.update(evaluate(model, tokenizer, server, val, args, out, step, score))
                metrics["time/eval_seconds"] = perf_counter() - t3

            metrics["time/work_seconds"] = work_seconds
            metrics["time/elapsed_seconds"] = previous_elapsed + (perf_counter() - start_time)
            if not all(math.isfinite(v) for v in metrics.values()):
                raise FloatingPointError(f"第 {step} 轮出现非有限指标 {metrics}")
            append_json(out / "metrics.jsonl", {"step": step, **metrics})
            print(step, " ".join(f"{k}={v:.6g}" for k, v in metrics.items()), flush=True)
            if tracker is not None:
                tracker.log(metrics, step=step)

            # 8.10.6 断点的边界始终是一个完整 Rollout，不写入半轮权重或旧概率。
            if should_save(args, step):
                save_checkpoint(out, args, step, model, optimizer, order, cursor, rng)
                saved_step = step

            if step > 0 and step == args.review_at:
                print(f"请检查 {out} 的日志。等待期间 GPU 仍计费。")
                print(f"最新断点 {checkpoint}" if saved_step == step else "当前轮未保存断点。")
                paused_at = perf_counter()
                answer = input("输入 y 继续本次训练，其他输入结束。")
                start_time += perf_counter() - paused_at
                if answer.strip().lower() != "y":
                    raise SystemExit("人工检查提前结束，后续批量任务应暂停。")

    finally:

        # ----------------------------------------------------
        # 8.11 释放实验资源
        # ----------------------------------------------------

        # 无论训练正常完成还是异常退出，
        # 都尝试关闭 vLLM Server 和 SwanLab
        try:

            if server is not None:
                server.stop()

        finally:

            if tracker is not None:
                tracker.finish()

    # 仅在明确选择临时恢复模式且整个循环、资源清理均正常完成时，
    # 清理本次运行创建的断点。保留历史实验和传给 --resume 的输入文件。
    if args.recovery_only and saved_step is not None:
        checkpoint.unlink()
        print(f"已完成训练，清理本次临时断点 {checkpoint}。")


# ============================================================
# 9. CPU 自测。只用合成数据与微型网络，不连接服务器，不写实验文件。
# ============================================================

def self_test() -> None:
    """在真实 grpo_train_step 上检查分组、缓存时序、更新次数和裁剪统计。"""
    import torch
    from types import SimpleNamespace

    class ToyTokenizer:
        pad_token_id = 0

        def encode(self, text, add_special_tokens=False):
            return [1 + ord(c) % 31 for c in text]

    class ToyPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Embedding(32, 32)
            self.calls = []

        def forward(self, input_ids):
            self.calls.append((self.training, torch.is_grad_enabled()))
            return SimpleNamespace(logits=self.table(input_ids))

    def score(text, truth):
        r = float(text.startswith(truth))
        return {"reward": r, "format_reward": 1.0, "answer_reward": r}

    def require(condition, detail):
        if not condition:
            raise AssertionError(detail)

    torch.set_num_threads(1)
    tokenizer = ToyTokenizer()
    # 32 个题组，首组有正负优势，每 4 组中有 1 组全错，回答长度不等。
    rows = expand_groups([(str(i), f"Q{i}?", "Y") for i in range(32)], 8)
    texts = [
        ("Y" if i % 4 != 3 and j < 2 else "N") + "." * ((i + j) % 5)
        for i in range(32) for j in range(8)
    ]
    for variant in VARIANTS:
        args = parse_args(["--variant", variant])
        torch.manual_seed(7)
        model = ToyPolicy()
        # 故意放大微型模型的学习率，让小样例也能观察到有效裁剪。
        opt = torch.optim.AdamW(model.parameters(), lr=0.1, betas=(0.9, 0.95), weight_decay=0)
        before = model.table.weight.detach().clone()
        stats, updates = train_one_rollout(model, tokenizer, opt, rows, texts, score, args, 1)
        n_cache = 0 if variant == "offpolicy_naive" else 32
        expected = [(False, False)] * n_cache + [(True, True)] * 24
        require(model.calls == expected, "旧策略前向次数或先后顺序错误")
        require(len(updates) == 32 and stats["train/optimizer_step"] == 32, "更新次数错误")
        require(int(opt.state[model.table.weight]["step"]) == 32, "AdamW 计数错误")
        require(not torch.equal(before, model.table.weight), "混合奖励未产生参数变化")
        require(stats["train/reward"] == 0.1875, "训练奖励错误")
        require(stats["train/zero_std_fraction"] == 0.25, "零方差题组比例错误")
        tokens = sum(len(t) for k, t in enumerate(texts) if (k // 8) % 4 != 3)
        require(stats["train/active_tokens"] == tokens, "熵统计分母错误")
        if args.cliprange is not None:
            count = sum(u["clip_count"] for u in updates)
            require(updates[0]["clip_count"] == 0, "首次更新的概率比应为 1")
            require(0 < count <= tokens, "合成样例没有触发预期的裁剪")
            require(stats["train/clip_fraction"] == count / tokens, "裁剪比例权重错误")
            require("clip_fraction" not in updates[3], "全零优势组不能伪造裁剪比例")
        else:
            require("train/clip_fraction" not in stats, "未裁剪方法记录了裁剪比例")
        print(f"PASS {variant}  256 条回答，32 次 AdamW 更新，旧概率前向 {n_cache} 次。")
    print("CPU 自测通过。未加载 OLMo、vLLM 或 SwanLab。")


if __name__ == "__main__":
    options = parse_args()
    if options.self_test:
        self_test()
    else:
        train(options)
