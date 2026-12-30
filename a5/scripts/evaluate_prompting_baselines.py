"""
使用三种 Prompting 策略评估 OLMo-2-0425-1B 在 GSM8K 数据集上的表现。

对应题目：Problem (prompting_baselines)

使用不同的 Prompt 引导同一个预训练模型生成答案
然后将生成结果与 GSM8K 测试集中的标准答案进行比较
评价不同 Prompting 策略的效果
"""

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from cs336_alignment.vllm_utils import VLLMServer
from cs336_alignment.drgrpo_grader import (
    question_only_reward_fn,
    r1_zero_reward_fn,
)


# ============================================================
# 1. 实验配置
# ============================================================

# Hugging Face 模型标识符
MODEL_ID = "allenai/OLMo-2-0425-1B"

DATA_PATH = Path("data/gsm8k/test.jsonl")
PROMPT_DIR = Path("cs336_alignment/prompts")
OUTPUT_DIR = Path("results/prompting_baselines")

# 统一管理三种 Prompting 策略的配置
PROMPT_CONFIGS = {
    "question_only":{
        "file": "question_only.prompt",
        "reward_fn": question_only_reward_fn,
        "use_stop": False,
    },
    "r1_zero": {
        "file": "r1_zero.prompt",
        "reward_fn": r1_zero_reward_fn,
        "use_stop": True,
    },
    "r1_zero_three_shot": {
        "file": "r1_zero_three_shot_gsm8k.prompt",
        "reward_fn": r1_zero_reward_fn,
        "use_stop": True,
    },
}


# ============================================================
# 2. 加载数据集
# ============================================================

def load_dataset(
        path: Path, # 数据文件的路径（Path 对象）
        limit: int | None = None,  # 默认值，如果不传 limit，它自动就是 None
) -> list[dict]:
    """
    加载 GSM8K 数据集，并提取问题和最终标准答案。

    参数：
        path：JSONL 数据文件路径。
        limit：最多加载的样本数量，None 表示加载全部样本。

    返回：
        包含 question 和 ground_truth 的字典列表。
    """

    # JSONL 文件的每一行都是一个独立的 JSON 对象
    with path.open("r", encoding="utf-8") as f:
        examples = [
            json.loads(line)
            for line in f
            if line.strip() # 如果这行不是空行/纯空白
        ]

    # 限制样本数量，主要用于正式实验前的短程测试
    if limit is not None:
        examples = examples[:limit]

    # GSM8K 的 answer 字段包含完整解题过程和最终答案
    # 最终答案位于 #### 之后，因此只提取该部分用于评分
    return [
        {
            "question": example["question"],
            # 奖励函数要求 ground_truth 参数仅包含答案
            "ground_truth":(
                example["answer"].split("####")[-1].strip() 
            ),
        }
        for example in examples
    ]


# ============================================================
# 3. 响应分类
# ============================================================

def classify_response(
        format_reward: float,
        answer_reward: float,
) -> int:
    """
    根据格式奖励和答案奖励，将模型响应划分为三类。

    Category 1：格式正确，答案正确。
    Category 2：格式正确，评分器判定答案错误。
    Category 3：格式错误，评分器判定答案错误。
    """

    if format_reward == 1 and answer_reward == 1:
        return 1

    if format_reward == 1 and answer_reward == 0:
        return 2

    if format_reward == 0 and answer_reward ==0:
        return 3

    # 检查是否出现不符合预期的奖励组合
    raise ValueError(
        f"Unexpected rewards: {format_reward}, {answer_reward}"
    )


# ============================================================
# 4. 评估单种 Prompt
# ============================================================

def evaluate_prompt(
        server: VLLMServer, # 接收一个 VLLMServer 类的实例
        examples: list[dict], # 经过预处理的 GSM8K 数据样本
        prompt_type: str, # 比如 "r1_zero"
        batch_size: int,
        seed: int,
) -> dict:

    """
    使用指定的 Prompting 策略评估模型在 GSM8K 上的表现。

    参数：
        server：已经启动的 vLLM 推理服务器。
        examples：待评估的数据样本。
        prompt_type：Prompting 策略名称。
        batch_size：每批提交给 vLLM 的问题数量。
        seed：生成响应时使用的随机种子。

    返回：
        包含格式正确率、答案正确率和各类响应数量的字典。
    """

    # 获取当前 Prompting 策略的配置
    config = PROMPT_CONFIGS[prompt_type]

    # 读取官方提供的提示词模板
    template = (
        PROMPT_DIR / config["file"]
    ).read_text(encoding="utf-8")

    # 选择与当前提示词格式对应的奖励函数
    reward_fn = config["reward_fn"]

    # --------------------------------------------------------
    # 4.1 设置生成超参数
    # --------------------------------------------------------

    sampling_params = {
        "temperature": 1.0, # 保留原始 Softmax 概率分布
        "top_p": 1.0,       # 不进行核采样概率截断
        "max_tokens": 512,   # 每个响应最多生成 512 个新 Token
        "n": 1,             # 每道题目生成一个响应
        "seed": seed,       # 固定随机种子
    }

    # 两种 R1-Zero 提示词均使用 <answer> 标签包裹最终答案
    # 当模型生成 </answer> 时停止生成，避免继续续写无关内容
    if config["use_stop"]:
        sampling_params["stop"] = ["</answer>"]

        # 保留停止字符串，确保评分函数能够识别完整答案标签
        sampling_params["include_stop_str_in_output"] = True # 是否在返回的文本中保留触发停止的字符串

    # --------------------------------------------------------
    # 4.2 初始化评价指标
    # --------------------------------------------------------

    # 统计三种响应类别的样本数量
    category_counts = {1: 0, 2: 0, 3: 0}

    # 累计格式奖励和答案奖励，用于计算最终正确率
    format_reward_sum = 0.0
    answer_reward_sum = 0.0

    # 每种 Prompting 策略对应一个独立的结果文件
    output_path = OUTPUT_DIR / f"{prompt_type}.jsonl"

    # --------------------------------------------------------
    # 4.3 批量生成模型响应
    # --------------------------------------------------------

    # 使用写入模式打开文件，重新运行时会覆盖已有结果
    with output_path.open("w", encoding="utf-8") as f:

        # 将测试集划分为多个推理 Batch，并显示评估进度
        # tqdm 监控循环进度
        for start in tqdm(  
            range(0, len(examples), batch_size), # 提供每个 Batch 的起始索引 
            desc=prompt_type,
        ):

            # 获取当前 Batch 的数据样本
            batch = examples[start:start + batch_size]

            # 将每道题目填入提示词模板中的 {question} 占位符
            prompts = [
                template.format(question=example["question"])
                for example in batch
            ]

            # 调用 vLLM 进行批量自回归生成
            # 此过程仅执行模型推理，不更新模型参数
            completions = server.generate_completions(
                prompts=prompts,
                sampling_params=sampling_params,
            ) # -> list[VLLMCompletion]  VLLMCompletion 是一个数据类（Dataclass），用于封装模型生成结果

            # 由于 n=1，每个 Prompt 应当对应一个 Completion
            # 检查生成数量，防止后续评分时出现样本错位或遗漏
            if len(completions) != len(batch):
                raise RuntimeError(
                    "Number of completions does not match "
                    "number of prompts."
                )

            # ------------------------------------------------
            # 4.4 计算奖励并统计评价指标
            # ------------------------------------------------

            # 将原始样本、完整提示词和模型响应一一对应
            for example, prompt, completion in zip(
                batch, prompts, completions
            ):

                # 调用官方奖励函数，对生成响应进行格式检查
                # 并将提取出的答案与标准答案进行比较
                rewards = reward_fn(
                    response=completion.text,
                    ground_truth=example["ground_truth"],
                )

                # 提取格式奖励和答案奖励，取值均为 0 或 1
                format_reward = rewards["format_reward"]
                answer_reward = rewards["answer_reward"]

                # 根据奖励组合确定响应类别
                category = classify_response(
                    format_reward,
                    answer_reward,
                )

                # 累计当前类别的响应数量
                category_counts[category] += 1 

                # 累计所有样本的奖励
                format_reward_sum += format_reward
                answer_reward_sum += answer_reward

                # ------------------------------------------------
                # 4.5 保存单个样本的完整评估结果
                # ------------------------------------------------

                # 保存原始响应，便于后续人工检查和错误分析
                record = {
                    "prompt_type": prompt_type, # 提示词类型
                    "question": example["question"], # 原始问题
                    "prompt": prompt, # 实际输入模型的完整提示词
                    "ground_truth": example["ground_truth"], # 标准答案
                    "response": completion.text, # 模型生成的响应
                    "finish_reason": completion.finish_reason, # 生成结束原因
                    "num_generated_tokens": len(
                        completion.token_ids
                    ), # 实际生成的 Token 数量
                    "format_reward": format_reward, # 格式奖励
                    "answer_reward": answer_reward, # 总奖励
                    "category": category, # 响应类别
                }

                # 将单个样本序列化为 JSON，并写入一行
                # ensure_ascii=False 表示保留原始 Unicode 字符
                # "\n"：保证每个样本独占一行
                f.write(
                    json.dumps(record, ensure_ascii=False) + "\n" # 将字典转换为 JSON 字符串
                )

            # 每完成一个 Batch 就刷新文件缓冲区
            # 避免程序异常退出时丢失尚未写入文件的结果
            f.flush()

    # --------------------------------------------------------
    # 4.6 汇总当前 Prompt 的评估结果
    # --------------------------------------------------------

    num_examples = len(examples)

    return {
        "prompt_type": prompt_type,
        "num_examples": num_examples,

        # 格式正确率 = 格式正确的响应数量 / 总样本数量
        "format_accuracy": format_reward_sum / num_examples,

        # 答案正确率 = 评分器判定正确的响应数量 / 总样本数量
        "answer_accuracy": answer_reward_sum / num_examples,

        # 三种响应类别的样本数量
        "category_1": category_counts[1],
        "category_2": category_counts[2],
        "category_3": category_counts[3],
    }


# ============================================================
# 5. 主函数
# ============================================================

def main():
    """
    加载数据集，启动 vLLM 服务器，依次评估三种 Prompting 策略，
    保存实验结果，并在实验结束后关闭推理服务器。
    """

    # --------------------------------------------------------
    # 5.1 解析命令行参数
    # --------------------------------------------------------

    parser = argparse.ArgumentParser()

    # 评估样本数量，默认使用整个测试集
    parser.add_argument("--limit", type=int, default=None)

    # 每次提交给 vLLM 的问题数量
    parser.add_argument("--batch-size", type=int, default=64)

    # 指定 vLLM 使用的 GPU 编号
    parser.add_argument("--gpu", type=int, default=0)

    # 随机种子，用于提高实验的可复现性
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()

    # 检查命令行参数的合法性
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    # --------------------------------------------------------
    # 5.2 加载数据集并初始化输出目录
    # --------------------------------------------------------

    examples = load_dataset(DATA_PATH, args.limit)

    # 防止空数据集导致后续计算正确率时出现除零错误
    if not examples:
        raise ValueError("Dataset is empty.")

    # 创建实验结果目录
    # parents=True：自动创建不存在的父目录
    # exist_ok=True：目录已经存在时不报错
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 打印实验配置信息
    print(f"Model: {MODEL_ID}")
    print(f"Evaluation samples: {len(examples)}")
    print(f"Batch size: {args.batch_size}")
    print(f"GPU: {args.gpu}")
    print(f"Seed: {args.seed}")

    # --------------------------------------------------------
    # 5.3 初始化 vLLM 推理服务器
    # --------------------------------------------------------

    server = VLLMServer(
        model_id=MODEL_ID,
        gpu=args.gpu,
        seed=args.seed,

        # vLLM 的 GPU 显存使用比例
        # 用于规划模型权重、KV Cache 等推理所需的显存
        gpu_memory_utilization=0.9,
    )

    # 保存三种 Prompting 策略的汇总评价指标
    summaries = {}

    # --------------------------------------------------------
    # 5.4 依次执行三组评估实验
    # --------------------------------------------------------

    try:
        # 启动 vLLM 服务器并加载模型权重
        server.start()

        # 遍历三种 Prompting 策略
        for prompt_type in PROMPT_CONFIGS:

            summary = evaluate_prompt(
                server=server,
                examples=examples,
                prompt_type=prompt_type,
                batch_size=args.batch_size,
                seed=args.seed,
            )

            summaries[prompt_type] = summary

            print(json.dumps(summary, indent=4))

            with (OUTPUT_DIR / "summary.json").open(
                "w", encoding="utf-8"
            ) as f:
                json.dump(summaries, f, indent=4)

    finally:
        # 无论实验是否正常结束，都尝试关闭服务器
        server.stop()


if __name__ == "__main__":
    main()




