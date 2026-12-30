"""
CS336 Assignment 5 Section 4.3(c)

读取四个随机种子的 GRPO 实验日志，
计算跨 Seed 统计量并绘制八项实验指标曲线。
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# 1. 实验配置
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = PROJECT_ROOT / "results" / "grpo_standard_v2"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"

SEEDS = [0, 1, 2, 3]

NUM_STEPS = 200
EVAL_EVERY = 10

PREFIX = "grpo_standard_v2"


# 指标字段、图表标题、纵轴名称
METRICS = {
    "train/loss": (
        "Training Loss",
        "Policy Gradient Loss",
    ),
    "train/grad_norm": (
        "Gradient Norm",
        "Gradient Norm",
    ),
    "train/token_entropy": (
        "Token Entropy",
        "Entropy (nats)",
    ),
    "train/reward": (
        "Training Total Reward",
        "Reward",
    ),
    "train/format_reward": (
        "Training Format Reward",
        "Format Reward",
    ),
    "val/reward": (
        "Validation Total Reward",
        "Reward",
    ),
    "val/format_reward": (
        "Validation Format Reward",
        "Format Reward",
    ),
    "val/response_length": (
        "Validation Average Response Length",
        "Response Length (tokens)",
    ),
}


# ============================================================
# 2. 读取实验日志
# ============================================================

def load_metrics(seed: int) -> dict[int, dict]:
    """读取单个 Seed 的指标，并以 step 为键组织数据。"""

    seed_dir = RESULT_DIR / f"seed_{seed}"

    config_path = seed_dir / "config.json"
    metrics_path = seed_dir / "metrics.jsonl"

    # 读取实验配置
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    if config["seed"] != seed:
        raise ValueError(f"Seed {seed}: 配置中的 seed 不一致")

    if config["steps"] != NUM_STEPS:
        raise ValueError(f"Seed {seed}: 训练步数不一致")

    if config["eval_every"] != EVAL_EVERY:
        raise ValueError(f"Seed {seed}: 验证间隔不一致")

    if config["n_val"] != 1024:
        raise ValueError(f"Seed {seed}: 验证集规模不一致")

    # 读取 JSONL 日志
    records = {}

    with metrics_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            record = json.loads(line)
            step = record["step"]

            if step in records:
                raise ValueError(
                    f"Seed {seed}: Step {step} 重复"
                )

            records[step] = record

    # 检查训练步是否完整
    expected_steps = set(range(NUM_STEPS + 1))

    if set(records) != expected_steps:
        missing = expected_steps - set(records)
        extra = set(records) - expected_steps

        raise ValueError(
            f"Seed {seed}: 缺失步数 {missing}, 额外步数 {extra}"
        )

    return records


# ============================================================
# 3. 提取指标并计算跨 Seed 统计量
# ============================================================

def aggregate_metric(
    all_records: dict,
    metric: str,
) -> dict:
    """提取指定指标，并沿 Seed 维度计算统计量。"""

    # 确定训练指标和验证指标的横坐标
    if metric.startswith("train/"):
        steps = np.arange(1, NUM_STEPS + 1)
    else:
        steps = np.arange(0, NUM_STEPS + 1, EVAL_EVERY)

    values = []

    # 每个 Seed 对应一行数据
    for seed in SEEDS:
        records = all_records[seed]

        seed_values = [
            records[step][metric]
            for step in steps
        ]

        values.append(seed_values)

    # shape: (num_seeds, num_steps)
    values = np.asarray(values, dtype=np.float64)

    # 检查 NaN 和 Inf
    if not np.isfinite(values).all():
        raise ValueError(f"{metric} 存在 NaN 或 Inf")

    # 沿 Seed 维度计算统计量
    mean = np.mean(values, axis=0)
    std = np.std(values, axis=0, ddof=1)
    minimum = np.min(values, axis=0)
    maximum = np.max(values, axis=0)

    return {
        "steps": steps,
        "values": values,
        "mean": mean,
        "std": std,
        "min": minimum,
        "max": maximum,
    }


# ============================================================
# 4. 绘制单个指标
# ============================================================

def plot_metric(
    metric: str,
    statistics: dict,
    title: str,
    ylabel: str,
) -> None:
    """绘制跨 Seed 均值曲线和 Min–Max 阴影。"""

    steps = statistics["steps"]
    mean = statistics["mean"]
    minimum = statistics["min"]
    maximum = statistics["max"]

    is_train = metric.startswith("train/")

    # 训练和验证使用不同颜色
    color = "#2563A6" if is_train else "#00897B"

    fig, ax = plt.subplots(figsize=(8, 4.5))

    # 绘制最大值和最小值之间的阴影
    ax.fill_between(
        steps,
        minimum,
        maximum,
        color=color,
        alpha=0.18,
        linewidth=0,
        label="Min–Max across 4 seeds",
    )

    # 绘制均值曲线
    ax.plot(
        steps,
        mean,
        color=color,
        linewidth=1.8,
        marker=None if is_train else "o",
        markersize=4,
        label="Mean",
    )

    # 设置标题与坐标轴
    ax.set_title(
        title,
        fontsize=14,
        fontweight="bold",
        pad=12,
    )

    ax.set_xlabel("GRPO Step", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)

    ax.set_xlim(0, NUM_STEPS)

    # 奖励取值范围为 [0, 1]
    if metric.endswith("reward"):
        ax.set_ylim(-0.02, 1.05)

    # 美化图表
    ax.grid(
        True,
        linestyle="--",
        alpha=0.3,
        linewidth=0.8,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="best",
        frameon=False,
        fontsize=10,
    )

    fig.tight_layout()

    # 保存图片
    filename = f"{PREFIX}_{metric.replace('/', '_')}.png"
    save_path = FIGURE_DIR / filename

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {save_path}")


# ============================================================
# 5. 保存全部统计结果
# ============================================================

def save_statistics(all_statistics: dict) -> None:
    """将每个指标、每个 Step 的统计量保存为 CSV。"""

    save_path = RESULT_DIR / f"{PREFIX}_summary.csv"

    with save_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "metric",
            "step",
            "seed_0",
            "seed_1",
            "seed_2",
            "seed_3",
            "mean",
            "std",
            "min",
            "max",
        ])

        for metric, stats in all_statistics.items():
            for i, step in enumerate(stats["steps"]):
                writer.writerow([
                    metric,
                    step,
                    *stats["values"][:, i],
                    stats["mean"][i],
                    stats["std"][i],
                    stats["min"][i],
                    stats["max"][i],
                ])

    print(f"Saved: {save_path}")


# ============================================================
# 6. 计算最终验证准确率
# ============================================================

def evaluate_final_accuracy(all_records: dict) -> None:
    """计算四个 Seed 在最终训练步的验证准确率。"""

    initial_accuracies = np.asarray([
        all_records[seed][0]["val/accuracy"]
        for seed in SEEDS
    ], dtype=np.float64)

    final_accuracies = np.asarray([
        all_records[seed][NUM_STEPS]["val/accuracy"]
        for seed in SEEDS
    ], dtype=np.float64)

    for values in (initial_accuracies, final_accuracies):
        if not np.all((values >= 0) & (values <= 1)):
            raise ValueError("验证准确率存在无效值")

    initial_mean = np.mean(initial_accuracies)
    final_mean = np.mean(final_accuracies)
    final_std = np.std(final_accuracies, ddof=1)

    improvement = final_mean - initial_mean

    print("\n" + "=" * 50)
    print("Final Validation Accuracy")
    print("=" * 50)

    for seed, accuracy in zip(SEEDS, final_accuracies):
        print(f"Seed {seed}: {accuracy:.4%}")

    print("-" * 50)
    print(f"Initial mean: {initial_mean:.4%}")
    print(f"Final mean: {final_mean:.4%}")
    print(f"Sample std: {final_std * 100:.4f} pp")
    print(f"Improvement: {improvement * 100:.4f} pp")
    print(f"Target: 25%")
    print(f"Target achieved: {final_mean >= 0.25}")


# ============================================================
# 7. 主程序
# ============================================================

def main():

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # 读取全部 Seed 的实验结果
    all_records = {
        seed: load_metrics(seed)
        for seed in SEEDS
    }

    # 汇总八项指标
    all_statistics = {
        metric: aggregate_metric(all_records, metric)
        for metric in METRICS
    }

    # 计算最终验证准确率
    evaluate_final_accuracy(all_records)

    # 绘制八张实验曲线
    for metric, (title, ylabel) in METRICS.items():

        plot_metric(
            metric=metric,
            statistics=all_statistics[metric],
            title=title,
            ylabel=ylabel,
        )

    # 保存统计结果
    save_statistics(all_statistics)


if __name__ == "__main__":
    main()