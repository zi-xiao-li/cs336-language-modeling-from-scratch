"""
使用 On-policy GRPO 及其变体在 GSM8K 上训练 OLMo-2-0425-1B。

对应题目：
Problem (grpo_experiments_standard_on_policy) (a)
Problem (grpo_experiments_variants_on_policy)

在 a5 根目录运行示例：
python -m scripts.train_grpo_exp007 --variant dr_grpo --seed 0 --check
默认不写完整断点。--save-every 50 保留最新一份，--recovery-only 在正常完成后清理。
恢复时保持模型和超参数一致，--resume 指向 last.pt，--output 使用新的输出目录。
续跑会新建 SwanLab 记录，仅上传恢复后的步骤，完整历史保存在新目录的 JSONL。

主要功能：
1. 加载训练集、验证集及 Prompt 模板。
2. 初始化模型、Tokenizer、优化器和 vLLM Server。
3. 使用当前策略生成 Rollouts。
4. 执行 GRPO 策略梯度更新。
5. 同步模型权重并定期评估验证集表现。
6. 使用 SwanLab 和 JSONL 记录实验指标及生成样例。

默认采用双卡训练：
    GPU 0：Hugging Face 模型训练。
    GPU 1：vLLM 推理及 Rollout 生成。

同时提供单卡 Hugging Face 生成方案作为备选。
"""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import socket
import sys
import tempfile
from pathlib import Path


# ============================================================
# 1. 实验配置
# ============================================================

# (奖励基线，优势归一化，损失归一化)
VARIANTS = {
    "grpo":          ("mean", "std",  "sequence"),
    "grpo_constant": ("mean", "std",  "constant"),
    "dr_grpo":       ("mean", "none", "constant"),
    "rft":           ("none", "none", "constant"),
    "maxrl":         ("mean", "mean", "constant"),
}


def configure_variant(args: argparse.Namespace) -> None:
    """保存解析后的训练参数，供训练、--check、config.json 和 SwanLab 共用。"""
    args.baseline, args.advantage_normalizer, args.loss_normalization = VARIANTS[args.variant]
    args.importance_reweighting_method = "none"
    # 作业第 27 页，Z 使用过滤前的整个 rollout batch 和最大生成长度。
    args.normalization_constant = (
        args.batch_size * args.max_tokens
        if args.loss_normalization == "constant" else None
    )
    if args.output is None:
        args.output = (
            "outputs/grpo_standard" if args.variant == "grpo"
            else f"outputs/exp007_on_policy/{args.variant}"
        )


def run_name(args: argparse.Namespace) -> str:
    name = f"{args.variant}-{args.backend}-lr{args.lr:g}-seed{args.seed}"
    if args.resume:
        name += f"-resume{args.resume_from_step}"
    return name


def parse_args() -> argparse.Namespace:
    """
    解析命令行参数并检查超参数的合法性。
    """

    parser = argparse.ArgumentParser(description=__doc__) # 命令行参数解析器 parser

    # --------------------------------------------------------
    # 1.1 模型及数据集配置
    # --------------------------------------------------------

    parser.add_argument(
        "--model",
        type=str,
        default="allenai/OLMo-2-0425-1B",
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default="cs336_alignment/prompts/r1_zero.prompt",
    )

    parser.add_argument(
        "--train-file",
        type=str,
        default="data/gsm8k/train.jsonl",
    )

    parser.add_argument(
        "--val-file",
        type=str,
        default="data/gsm8k/test.jsonl",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出父目录，其下自动建立 seed_N。省略时各变体使用独立目录。",
    )

    # 选择推理后端
    parser.add_argument(
        "--backend",
        choices=["vllm", "hf"],
        default="vllm",
        help="vllm 使用双卡，hf 使用单卡交替推理和训练",
    )

    # --------------------------------------------------------
    # 1.2 训练超参数
    # --------------------------------------------------------

    parser.add_argument("--seed", type=int, default=0)

    # 模型参数更新次数
    parser.add_argument("--steps", type=int, default=200)

    # 训练集和验证集的问题数量
    parser.add_argument("--n-train", type=int, default=6400)
    parser.add_argument("--n-val", type=int, default=1024)

    # 每次参数更新使用的 Response 数量
    # 标准 On-policy GRPO 中 rollout_batch_size = train_batch_size
    parser.add_argument("--batch-size", type=int, default=256)

    # 每个 Prompt 生成的 Response 数量
    parser.add_argument("--group-size", type=int, default=8)

    # 每次参数更新包含的 Microbatch 数量
    parser.add_argument("--grad-accum", type=int, default=32)

    # 学习率
    parser.add_argument("--lr", type=float, default=1e-5)

    # 梯度范数裁剪上限
    parser.add_argument("--max-grad-norm", type=float, default=1.0)

    # --------------------------------------------------------
    # 1.3 采样超参数
    # --------------------------------------------------------

    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=512)

    # 每次提交给推理后端的输入数量
    parser.add_argument(
        "--generation-batch",
        type=int,
        default=None,
        help="推理分批大小，默认 vLLM 为 256，单卡 HF 为 8",
    )

    # --------------------------------------------------------
    # 1.4 日志和评估配置
    # --------------------------------------------------------

    # 每隔多少个训练步骤进行一次验证
    parser.add_argument("--eval-every", type=int, default=10)

    # 每隔多少个训练步骤保存一次训练 Rollouts
    parser.add_argument("--log-every", type=int, default=40)

    # 可选：在指定训练步骤暂停，人工检查训练效果
    parser.add_argument(
        "--review-at",
        type=int,
        default=0,
        help="指定步数验证后等待人工确认，0 表示不暂停",
    )

    # 是否启用 SwanLab
    parser.add_argument(
        "--swanlab",
        action="store_true",
        help="将训练和验证指标上传至 SwanLab",
    )

    # 仅检查配置和数据，不启动正式训练
    parser.add_argument(
        "--check",
        action="store_true",
        help="检查配置、数据和分组，不加载模型",
    )

    parser.add_argument(
        "--variant", choices=tuple(VARIANTS), default="grpo",
        help="选择 On-policy 算法，默认保持标准 GRPO。",
    )
    parser.add_argument(
        "--save-every", type=int, default=0, metavar="N",
        help="每 N 步及末步滚动保存 last.pt，0 表示关闭。",
    )
    parser.add_argument(
        "--recovery-only", action="store_true",
        help="仅用于故障恢复，正常完成时不保存末步并清理本次创建的临时断点。",
    )
    parser.add_argument(
        "--resume", metavar="PATH",
        help="从可信的 last.pt 继续到 --steps 指定的总步数，用 --output 指定新目录。",
    )

    args = parser.parse_args()
    configure_variant(args)
    if args.save_every < 0 or (args.recovery_only and args.save_every == 0):
        parser.error("--save-every 不能为负，使用 --recovery-only 时必须大于 0。")

    # --------------------------------------------------------
    # 1.5 检查参数合法性
    # --------------------------------------------------------

    if args.generation_batch is None:
        args.generation_batch = (
            256 if args.backend == "vllm" else 8
        )

    if not 0 <= args.seed < 2**31:
        parser.error("seed 应为 [0, 2**31) 内的整数。")

    if min(
        args.steps,
        args.n_train,
        args.n_val,
        args.batch_size,
        args.grad_accum,
        args.generation_batch,
        args.max_tokens,
        args.eval_every,
        args.log_every,
    ) <= 0:
        parser.error("步数、样本数、批次大小和间隔必须为正数。")

    # GRPO 需要至少两个回答进行组内比较
    # 每个 Batch 必须包含完整的 Group
    if (
        args.group_size < 2
        or args.batch_size % args.group_size != 0
    ):
        parser.error(
            "group_size 至少为 2，且必须整除 batch_size。"
        )

    # 检查梯度累积步数是否过大，以及训练集中的问题数量是否足够组成一个 batch
    if (
        args.grad_accum > args.batch_size
        or args.n_train < args.batch_size // args.group_size
    ):
        parser.error(
            "梯度累积步数或训练问题数与 batch_size 不匹配。"
        )

    if not (
        0 < args.top_p <= 1
        and args.temperature > 0
        and args.lr > 0
        and args.max_grad_norm > 0
    ):
        parser.error("请检查采样参数、学习率和梯度范数上限。")

    # 人工暂停功能需要交互式终端
    if (
        not args.check
        and args.review_at
        and not (
            0 < args.review_at < args.steps
            and sys.stdin.isatty()
        )
    ):
        parser.error(
            "--review-at 需要交互式终端，且必须小于总步数。"
        )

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
# 6. GRPO 主训练循环
# ============================================================

# ============================================================
# 断点保存与恢复。仅训练进程写入，不保存 vLLM 的推理副本。
# ============================================================

LOG_FILES = ("metrics.jsonl", "rollouts.jsonl")


def checkpoint_config(args: argparse.Namespace) -> dict:
    """只允许更改目标总步数、输出位置、日志服务及断点相关选项。"""
    runtime = {
        "steps", "output", "swanlab", "check", "review_at", "save_every",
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
        "version": 1,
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
    if state.get("version") != 1:
        raise ValueError("不支持的断点版本。")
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

    batch = args.batch_size // args.group_size
    per_epoch = args.n_train // batch
    expected_cursor = ((step - 1) % per_epoch + 1) * batch
    if state["cursor"] != expected_cursor or sorted(state["order"]) != list(range(args.n_train)):
        raise ValueError("断点中的训练样本顺序或游标无效。")
    metrics = state["logs"]["metrics.jsonl"].splitlines()
    if [json.loads(line)["step"] for line in metrics] != list(range(step + 1)):
        raise ValueError("断点中的指标记录缺失或重复。")
    return state


def restore_rng(state, rng):
    """在模型、优化器和 vLLM 完成初始化与同步之后恢复训练端随机状态。"""
    import torch

    rng.setstate(state["shuffle_rng"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"], device=0)


def train(args: argparse.Namespace) -> None:
    """
    执行标准 On-policy GRPO 或指定变体的训练循环。
    """

    import torch

    from cs336_alignment.checkpoint import get_model_and_tokenizer
    from cs336_alignment.grpo import grpo_train_step
    from scripts.evaluate_prompting_baselines import PROMPT_CONFIGS

    # --------------------------------------------------------
    # 6.1 加载奖励函数、Prompt 模板及数据集
    # --------------------------------------------------------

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

    # 每个训练步骤需要抽取的原始问题数量
    # 256 / 8 = 32
    prompts_per_step = args.batch_size // args.group_size

    # 指纹随配置一起记录。相同路径下的数据或模板被替换时，拒绝继续旧实验。
    args.input_sha256 = {
        key: hashlib.sha256(Path(getattr(args, key)).read_bytes()).hexdigest()
        for key in ("train_file", "val_file", "prompt")
    }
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
        f"normalization_constant={args.normalization_constant} "
        f"importance_reweighting_method={args.importance_reweighting_method}"
    )
    print(f"输出目录 {out}，本次执行第 {first_step} 至 {args.steps} 步。")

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
    # 6.2 本地检查模式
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
            len(group) != args.batch_size
            or group[::args.group_size] != questions
        ):
            raise RuntimeError(
                "Prompt 与标准答案展开顺序不正确。"
            )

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
    # 6.3 检查 GPU 数量并设置随机种子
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
    # 6.4 初始化实验结果目录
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

    if state is not None:
        for name in LOG_FILES:
            (out / name).write_text(state["logs"][name], encoding="utf-8")

    server = None
    tracker = None
    saved_step = None

    try:

        # ----------------------------------------------------
        # 6.5 初始化 SwanLab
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
        # 6.6 初始化 vLLM Server
        # ----------------------------------------------------

        if args.backend == "vllm":

            server = build_server(args)

            # 启动推理服务器并等待模型加载完成
            server.start()

        # ----------------------------------------------------
        # 6.7 加载训练模型及 Tokenizer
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
        # 6.8 初始化 AdamW 优化器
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

        # ----------------------------------------------------
        # 6.9 初始化权重同步通信组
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
        # 6.10 执行 GRPO 训练循环
        # ----------------------------------------------------

        if state is not None:
            restore_rng(state, rng)
            del state

        # 新实验从 Step 0 验证开始，续跑从断点后的第一个训练步开始。
        for step in range(first_step, args.steps + 1):

            # 保存当前步骤需要记录的指标
            metrics = {}

            # 进入评估模式，准备生成 Rollouts
            model.eval()

            if step > 0:

                # --------------------------------------------
                # 6.10.1 抽取当前 Batch 的训练问题
                # --------------------------------------------

                # 如果剩余问题不足以组成完整 Batch，
                # 则重新打乱训练集并从头开始
                if cursor + prompts_per_step > len(data):

                    rng.shuffle(order)
                    cursor = 0

                questions = [data[i] for i in order[cursor:cursor + prompts_per_step]]

                # 更新下一批次数据的起始索引
                cursor += prompts_per_step

                # --------------------------------------------
                # 6.10.2 使用当前策略生成训练 Rollouts
                # --------------------------------------------

                rows, texts, lengths = generate(
                    model,
                    tokenizer,
                    server,
                    questions,
                    args,
                    n=args.group_size,
                    step=step, # 不同的随机种子可以使组内生成不同的答案，因为本题是随机采样
                )

                # 定期保存训练 Rollouts
                if (
                    step == 1
                    or step % args.log_every == 0
                    or step == args.steps
                ):

                    record_samples(
                        out,
                        step,
                        "train",
                        rows,
                        texts,
                        lengths,
                        score,
                        len(rows),
                    )

                # --------------------------------------------
                # 6.10.3 执行一次 GRPO 参数更新
                # --------------------------------------------

                # 将模型切换至训练模式
                model.train()

                # 复用之前实现的 GRPO 训练步骤
                # 内部已经完成：
                # 奖励计算、Advantage 计算、梯度累积、
                # 梯度裁剪、参数更新以及梯度清空
                loss, meta = grpo_train_step(
                    model=model,
                    tokenizer=tokenizer,
                    optimizer=optimizer,
                    gradient_accumulation_steps=args.grad_accum,
                    max_grad_norm=args.max_grad_norm,
                    reward_fn=score,

                    # 每个 Prompt 重复 G 次
                    repeated_prompts=[
                        r[1] for r in rows
                    ],

                    # 当前策略生成的回答
                    rollout_responses=texts,

                    # 每个标准答案重复 G 次
                    repeated_ground_truths=[
                        r[2] for r in rows
                    ],

                    group_size=args.group_size,

                    # 当前算法配置。常数归一化始终使用过滤前的全局分母。
                    baseline=args.baseline,
                    advantage_normalizer=args.advantage_normalizer,
                    importance_reweighting_method=args.importance_reweighting_method,
                    loss_normalization=args.loss_normalization,
                    normalization_constant=args.normalization_constant,
                )

                # --------------------------------------------
                # 6.10.4 记录训练指标
                # --------------------------------------------

                metrics = {
                    # GRPO 策略梯度损失
                    # sequence 按序列平均，constant 使用过滤前的全局分母
                    "train/loss": float(loss),

                    # 梯度范数（Gradient Norm）
                    # 梯度累积完成后、梯度裁剪前，所有模型参数梯度的全局 L2 范数
                    "train/grad_norm": float(
                        meta["grad_norm"]
                    ),

                    # Token 熵（Token Entropy）
                    # 仅统计实际经过前向传播的回答，全零优势 Batch 中该值为占位零
                    # 衡量模型生成时的不确定性，熵越高，预测分布越分散
                    "train/token_entropy": float(
                        meta["token_entropy"]
                    ),

                    # 平均训练奖励（Mean Reward）
                    # 当前 Batch 中所有回答的平均奖励，本实验中等于答案正确率
                    "train/reward": float(
                        meta["mean_reward"]
                    ),

                    # 平均格式奖励（Mean Format Reward）
                    # 当前 Batch 中符合 r1_zero 格式要求的回答比例
                    "train/format_reward": float(
                        meta["mean_format_reward"]
                    ),
                }

                # 记录组内奖励标准差为 0 的 Group 比例
                # 对 RFT 而言，全对的组仍有梯度，不能把该比例解释成过滤比例。
                if "zero_std_fraction" in meta:

                    metrics["train/zero_std_fraction"] = float(
                        meta["zero_std_fraction"]
                    )

                # 检查是否出现 NaN 或 Inf
                if not all(
                    math.isfinite(v)
                    for v in metrics.values()
                ):
                    raise FloatingPointError(
                        f"第 {step} 步出现非有限值：{metrics}"
                    )

                # --------------------------------------------
                # 6.10.5 同步更新后的模型权重
                # --------------------------------------------

                model.eval()

                if server is not None:

                    # 保证下一轮采样使用最新的策略模型
                    server.sync_policy_weights(model)

            # ------------------------------------------------
            # 6.10.6 定期在验证集上评估模型
            # ------------------------------------------------

            if (
                step % args.eval_every == 0
                or step in (args.steps, args.review_at)
            ):

                val_metrics = evaluate(
                    model,
                    tokenizer,
                    server,
                    val,
                    args,
                    out,
                    step,
                    score,
                )

                # 将验证指标合并至当前步骤的指标字典
                metrics.update(val_metrics)

            # ------------------------------------------------
            # 6.10.7 保存实验指标
            # ------------------------------------------------
            
            # 将当前步骤的指标写入本地 JSONL 文件
            append_json(
                out / "metrics.jsonl",
                {
                    "step": step,
                    **metrics,
                }
            )

            # 在终端输出当前步骤的指标
            print(
                step,
                " ".join(
                    f"{k}={v:.6g}"
                    for k, v in metrics.items()
                ),
                flush=True,
            )

            # 同步记录至 SwanLab
            if tracker is not None:

                tracker.log(
                    metrics,
                    step=step,
                )

            # 保存发生在优化器更新、权重同步、验证及日志写入之后。
            # recovery-only 仅保留中断保护，正常跑完时不再写末步大文件。
            if should_save(args, step):
                save_checkpoint(out, args, step, model, optimizer, order, cursor, rng)
                saved_step = step

            # ------------------------------------------------
            # 6.10.8 可选的人工检查
            # ------------------------------------------------

            if step > 0 and step == args.review_at:

                print(
                    f"请查看 {out}/rollouts.jsonl 和验证曲线。"
                    "等待时 GPU 仍计费。"
                )

                print(f"最新断点 {checkpoint}" if saved_step == step else "当前步未保存断点。")
                answer = input("输入 y 继续本次训练，其他输入结束：")

                if answer.strip().lower() != "y":
                    raise SystemExit("已按人工检查要求提前结束，后续批量任务应暂停。")

    finally:

        # ----------------------------------------------------
        # 6.11 释放实验资源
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
# 7. 程序入口
# ============================================================

if __name__ == "__main__":

    train(parse_args())
