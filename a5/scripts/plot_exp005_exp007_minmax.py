#!/usr/bin/env python3
"""CS336 A5 | 从本地训练记录生成 EXP-005、EXP-007 的四张 SVG 图和两张表。

在 a5 根目录执行 python3 scripts/plot_exp005_exp007_minmax.py
仅依赖 Python 3.10+ 标准库，不访问网络、不启动训练。运行 --help 查看参数。
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
from statistics import mean, stdev, variance
from xml.sax.saxutils import escape

STEPS = list(range(0, 201, 10))
LRS = (5e-6, 1e-5, 2e-5)
LR_NAMES = ("5e-6", "1e-5", "2e-5")
LR_COLORS = ("#1269B3", "#087D68", "#C75219")
# 展示名、配色、baseline、advantage_normalizer、loss_normalization
METHODS = {
    "grpo":          ("Standard GRPO", "#192536", "mean", "std",  "sequence"),
    "grpo_constant": ("GRPO_constant", "#2468C9", "mean", "std",  "constant"),
    "dr_grpo":       ("Dr. GRPO",      "#05805D", "mean", "none", "constant"),
    "rft":           ("RFT",           "#C5520B", "none", "none", "constant"),
    "maxrl":         ("MaxRL",         "#8449B5", "mean", "mean", "constant"),
}
# EXP-004 / 005 旧版 config 中没有 variant 等字段，仍可读取。
COMMON = dict(steps=200, eval_every=10, n_train=6400, n_val=1024,
              batch_size=256, group_size=8, grad_accum=32, max_tokens=512,
              temperature=1.0, top_p=1.0, max_grad_norm=1.0, backend="vllm")


def require(ok, path, message):
    if not ok:
        raise ValueError(f"{path}  {message}")


def read_config(folder):
    path = folder / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    require(isinstance(cfg, dict), path, "需要 JSON 对象")
    return cfg


def lr_folders(root):
    """按配置中的 lr 定位子目录，兼容 lr_5e-6 和 lr_5e-06 两种命名。"""
    if root is None:
        root = Path("results/exp005_lr")
        # 允许本地归档时重命名 EXP-005 父目录，不从其他实验拼接学习率。
        if not root.is_dir():
            candidates = sorted({p.parent.parent.parent for p in Path("results").rglob("seed_0/config.json")
                                 if not any(s.startswith(".") for s in p.parts)
                                 and "exp005" in p.parent.parent.parent.name.lower().replace("-", "").replace("_", "")})
            if len(candidates) == 1:
                root = candidates[0]
            elif len(candidates) > 1:
                raise ValueError(f"发现多个 EXP-005 目录，请用 --lr-dir 指定其中一个：{candidates}")
    found = {}
    for path in sorted(root.glob("*/seed_0/config.json")):
        lr = read_config(path.parent).get("lr")
        if lr not in (LRS[0], LRS[2]):
            continue
        require(lr not in found, path, f"学习率 {lr} 有多个目录，请核对")
        found[lr] = path.parent.parent
    for lr in (LRS[0], LRS[2]):
        require(lr in found, root, f"缺少 lr={lr} 的 */seed_0/config.json，请核对 --lr-dir")
    return found


def load_run(folder, method, lr, seed, reference):
    """校验单个 Seed，返回两个指标按验证步排列的原始值。"""
    cfg = read_config(folder)
    expected = {**COMMON, "seed": seed, "lr": lr}
    _, _, baseline, adv, loss = METHODS[method]
    algo = dict(variant=method, baseline=baseline, advantage_normalizer=adv,
                loss_normalization=loss, importance_reweighting_method="none")
    if method != "grpo":
        algo["normalization_constant"] = COMMON["batch_size"] * COMMON["max_tokens"]
    expected.update({k: v for k, v in algo.items() if method != "grpo" or k in cfg})
    for key, value in expected.items():
        require(cfg.get(key) == value, folder,
                f"{key} 应为 {value!r}，实际为 {cfg.get(key)!r}")

    # 同一模型在旧版配置中可能是 Hub ID，新版可能是本地 snapshot 路径。
    require("olmo-2-0425-1b" in str(cfg.get("model", "")).lower(), folder, "模型不匹配")
    prompt = (folder / "prompt.txt").read_text(encoding="utf-8-sig").strip()
    require(prompt and prompt == reference.setdefault("template", prompt), folder,
            "prompt.txt 为空或与其他运行不同")
    for key in ("train_file", "val_file", "prompt"):
        name = Path(cfg[key]).name
        require(name == reference.setdefault(key, name), folder, f"{key} 文件名不一致")
    if cfg.get("input_sha256"):
        hashes = cfg["input_sha256"]
        require(hashes == reference.setdefault("input_sha256", hashes), folder,
                "训练集、验证集或 Prompt 的哈希不一致")

    path = folder / "metrics.jsonl"
    indices, eval_steps = [], []
    values = {"val/reward": [], "val/accuracy": []}
    with path.open(encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} 第 {line_no} 行 JSON 解析失败") from exc
            step = row.get("step") if isinstance(row, dict) else None
            require(type(step) is int and step == len(indices), path,
                    f"第 {line_no} 行期望 Step {len(indices)}，实际为 {step}，检查缺步、重复或乱序")
            indices.append(step)
            for key, val in row.items():
                if isinstance(val, float):
                    require(math.isfinite(val), path, f"Step {step} 的 {key} 为 NaN 或 Inf")
            if step not in STEPS:
                require(not any(k in row for k in values), path, f"意外的验证步 {step}")
                continue
            eval_steps.append(step)
            for key in values:
                v = row.get(key)
                require(type(v) in (int, float) and 0 <= v <= 1, path,
                        f"Step {step} 的 {key} 缺失或越界")
                values[key].append(v)
    require(len(indices) == 201 and eval_steps == STEPS, path,
            f"应有 201 条记录、21 次验证，实际 {len(indices)} 条、{len(eval_steps)} 次")
    # 分开使用两种指标。即使将来奖励定义变化，也不互相代替。
    if values["val/reward"] != values["val/accuracy"]:
        print(f"提示  {folder} 的 reward 与 accuracy 不完全相同，已按各自定义统计。")
    return values


def load_data(args):
    use_lr, use_variants = args.only != "007", args.only != "005"
    reference = {}

    def group(root, method, lr, count):
        runs = [load_run(root / f"seed_{s}", method, lr, s, reference) for s in range(count)]
        print(f"通过  {root}  seed 0–{count-1}  每次 200 步、21 个验证点")
        return runs

    standard = group(args.base_dir, "grpo", LRS[1], 4 if use_variants else 2)
    rewards, accuracy = {}, {}
    if use_lr:
        folders = lr_folders(args.lr_dir)
        for lr in LRS:
            runs = standard[:2] if lr == LRS[1] else group(folders[lr], "grpo", lr, 2)
            rewards[lr] = [run["val/reward"] for run in runs]
    if use_variants:
        for method in METHODS:
            runs = standard if method == "grpo" else group(args.variants_dir / method, method, LRS[1], 4)
            # 先转成 0–100，标准差和差值的单位为 pp，样本方差的单位为 pp²。
            accuracy[method] = [[100 * v for v in run["val/accuracy"]] for run in runs]
    return rewards, accuracy


def final(runs):
    return [series[-1] for series in runs]


def stats(runs):
    """沿 Seed 维度计算 Step 200 的样本统计量，分母为 n-1。"""
    values = final(runs)
    return [*values, mean(values), stdev(values), variance(values)]


def tables(rewards, accuracy):
    if rewards:
        head = ["Learning rate", "Seed 0", "Seed 1", "Mean", "SD", "Variance"]
        rows = [[name, *stats(rewards[lr])] for lr, name in zip(LRS, LR_NAMES)]
        yield "exp005_final_reward", "EXP-005 · Step 200 验证奖励", head, rows, [6] * 5
    if accuracy:
        head = ["Method", "Seed 0 (%)", "Seed 1 (%)", "Seed 2 (%)", "Seed 3 (%)",
                "Mean (%)", "SD (pp)", "Variance (pp²)", "Δ vs. GRPO (pp)"]
        base = mean(final(accuracy["grpo"]))
        rows = [[METHODS[m][0], *stats(runs), mean(final(runs)) - base]
                for m, runs in accuracy.items()]
        rows.sort(key=lambda row: row[5], reverse=True)
        yield "exp007_final_accuracy", "EXP-007 · Step 200 验证准确率", head, rows, [2]*6 + [3, 2]


def render_table(title, head, rows, digits):
    """Markdown 展示值先计算再舍入，CSV 另存未舍入的数值。"""
    def md_line(cells):
        return "| " + " | ".join(cells) + " |"

    lines = [f"### {title}", "", md_line(head), md_line(["---"] + ["---:"]*(len(head)-1))]
    csv_buf = io.StringIO(newline="")
    writer = csv.writer(csv_buf, lineterminator="\n")
    writer.writerow(head)
    for row in rows:
        writer.writerow(row)
        cells = [row[0]] + [f"{v:.{n}f}" for v, n in zip(row[1:], digits)]
        if head[0] == "Method":
            cells[-1] = "—" if row[0] == METHODS["grpo"][0] else f"{row[-1]:+.2f}"
        lines.append(md_line(cells))
    note = ("仅比较匹配的 Seed 0、1。奖励采用原始 0–1 标度。" if len(head) == 6 else
            "使用 Seed 0–3。pp 表示百分点，差值为该方法均值减去 Standard GRPO 均值。")
    lines += ["", note + "SD 和方差均按跨 Seed 样本统计量计算（分母为 n−1）。", ""]
    return "\n".join(lines), csv_buf.getvalue()


# SVG 矢量图，无需 WSL 图形界面或额外 Python 依赖。
INK, MUTED, GRID = "#162739", "#506375", "#DCE5EB"
LEFT, RIGHT, TOP, BOTTOM = 92, 1066, 172, 563


class Figure:
    def __init__(self, exp, title, caption):
        self.parts = [
            '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="648" '
            'viewBox="0 0 1120 648" role="img">',
            f'<title>{escape(title)}</title><desc>{escape(caption)}</desc>',
            '<rect width="1120" height="648" fill="white"/>',
            '<g font-family="DejaVu Sans, Arial, sans-serif" font-size="16">',
        ]
        self.text(48, 36, exp, 14, "#126959", bold=True)
        self.text(1072, 36, "GSM8K    /    1,024 validation questions", 14, MUTED, "end")
        self.text(48, 78, title, 30, bold=True)
        self.text(48, 108, caption, 16, MUTED)

    def text(self, x, y, s, size=16, color=INK, align="start", bold=False):
        self.parts.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" '
                          f'fill="{color}" text-anchor="{align}" font-weight="{700 if bold else 400}">'
                          f'{escape(str(s))}</text>')

    def line(self, x1, y1, x2, y2, color=GRID, width=1, dash="none"):
        self.parts.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                          f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def dot(self, x, y, r, color, edge="white", width=1):
        self.parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}" '
                          f'stroke="{edge}" stroke-width="{width}"/>')

    def path(self, points, color, width=2.5, band=0):
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        if band:
            self.parts.append(f'<polygon points="{coords}" fill="{color}" fill-opacity="{band}"/>')
        else:
            self.parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" '
                              f'stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>')

    def xml(self):
        return "\n".join(self.parts + ["</g>", "</svg>", ""])


def axes(fig, label, low, high, percent=False):
    """保留完整阴影和误差棒。若均值减 SD 小于零，零刻度下方留出空间。"""
    tick = 10 if percent else .1
    ceiling = max(5, math.ceil(high/tick - 1e-9))
    upper, lower = ceiling*tick, min(0, low)

    def sy(v):
        return BOTTOM - (v-lower)/(upper-lower)*(BOTTOM-TOP)

    fig.text(LEFT, 145, label, 15, bold=True)
    for k in range(ceiling + 1):
        v = k*tick
        fig.line(LEFT, sy(v), RIGHT, sy(v), GRID if k else "#96A9B6")
        fig.text(LEFT-15, sy(v)+5, f"{v:.0f}%" if percent else f"{v:.1f}", 15, MUTED, "end")
    return sy


def lr_final(data):
    fig = Figure("EXP-005    /    STANDARD GRPO", "Final reward by learning rate",
                 "Step 200   ·   Mean ± 1 sample SD across matched seeds. Seed points are offset for readability.")
    values = [final(data[lr]) for lr in LRS]
    means, sds = list(map(mean, values)), list(map(stdev, values))
    sy = axes(fig, "Validation reward", min(m-s for m, s in zip(means, sds)),
              max(m+s for m, s in zip(means, sds))+.043)
    xs = [LEFT+116 + (RIGHT-LEFT-232)*math.log(lr/LRS[0])/math.log(LRS[-1]/LRS[0]) for lr in LRS]
    fig.line(662, 139, 694, 139, INK, 2.5)
    fig.dot(678, 139, 6, INK)
    fig.text(704, 145, "Mean ± SD", 15)
    for x, color, label in [(855, "#1867B8", "Seed 0"), (978, "#C5520B", "Seed 1")]:
        fig.dot(x, 139, 5.6, color)
        fig.text(x+13, 145, label, 15)
    fig.path(list(zip(xs, map(sy, means))), INK)
    for x, name, vals, avg, sd in zip(xs, LR_NAMES, values, means, sds):
        fig.line(x, sy(avg-sd), x, sy(avg+sd), INK, 2)
        for v in (avg-sd, avg+sd):
            fig.line(x-8, sy(v), x+8, sy(v), INK, 2)
        fig.dot(x, sy(avg), 7, INK, width=1.5)
        fig.dot(x-17, sy(vals[0]), 6, "#1867B8")
        fig.dot(x+17, sy(vals[1]), 6, "#C5520B")
        fig.text(x, sy(avg+sd)-13, f"{avg:.4f}", 17, INK, "middle", True)
        fig.text(x, BOTTOM+27, name, 16, INK, "middle")
    fig.text((LEFT+RIGHT)/2, 626, "Learning rate (log scale)", 16, MUTED, "middle")
    return fig.xml()


def curves(data, *, by_method):
    # 先画全部阴影，再画均值，防止后画的阴影遮住前面的曲线。
    if by_method:
        fig = Figure("EXP-007    /    ON-POLICY RL", "Validation accuracy during training",
                     "Learning rate 1e-5   ·   Seeds 0–3   ·   Lines show means. Shaded bands span the min–max range across seeds.")
        styles = [(*METHODS[m][:2], runs) for m, runs in data.items()]
        start, gaps = 291, (190, 198, 148, 106, 120)
    else:
        fig = Figure("EXP-005    /    STANDARD GRPO", "Validation reward during training",
                     "Matched seeds 0 and 1   ·   Lines show means. Shaded bands span the two observed values.")
        styles = list(zip(LR_NAMES, LR_COLORS, data.values()))
        start, gaps = 681, (142, 142, 120)
    bands = []
    for label, color, runs in styles:
        columns = list(zip(*runs))
        avg = list(map(mean, columns))
        # 每列对应同一条曲线在一个 Step 的全部 Seed，阴影取该列的最小值和最大值。
        lo, hi = list(map(min, columns)), list(map(max, columns))
        bands.append((label, color, avg, lo, hi))
    sy = axes(fig, "Validation accuracy" if by_method else "Validation reward",
              min(min(b[3]) for b in bands), max(max(b[4]) for b in bands), by_method)

    def sx(step):
        return LEFT+(RIGHT-LEFT)*step/STEPS[-1]

    def points(values):
        return [(sx(step), sy(v)) for step, v in zip(STEPS, values)]

    for step in range(0, 201, 20):
        fig.text(sx(step), BOTTOM+27, step, 15, MUTED, "middle")
    fig.text((LEFT+RIGHT)/2, 626, "Training step", 16, MUTED, "middle")
    for (label, color, avg, lo, hi), gap in zip(bands, gaps):
        fig.line(start, 139, start+26, 139, color, 3)
        fig.dot(start+13, 139, 3, color, color)
        fig.text(start+34, 145, label, 15, INK)
        start += gap
        fig.path(points(hi) + points(lo)[::-1], color, band=.105 if by_method else .15)
    for label, color, avg, _, _ in reversed(bands):
        base = label == METHODS["grpo"][0]
        fig.path(points(avg), color, width=3.5 if base else 2.5)
        for x, y in points(avg):
            fig.dot(x, y, 3.4 if base else 3, color, width=.65)
    return fig.xml()


def method_final(data):
    fig = Figure("EXP-007    /    ON-POLICY RL", "Final accuracy and variation across seeds",
                 "Step 200   ·   Small dots show seeds 0–3 from top to bottom. Large dots and bars show the mean ± 1 sample SD.")
    rows = sorted(data, key=lambda m: mean(final(data[m])), reverse=True)
    base = mean(final(data["grpo"]))
    summaries = [stats(data[m]) for m in rows]
    lows = [min(*s[:4], s[4]-s[5]) for s in summaries]
    highs = [max(*s[:4], s[4]+s[5]) for s in summaries]
    tick = max(1, math.ceil((max(highs)-min(lows))/7))
    lo = tick*math.floor((min(lows)-.25)/tick)
    hi = tick*math.ceil((max(highs)+.25)/tick)

    def sx(v):
        return 236 + 620*(v-lo)/(hi-lo)

    fig.text(48, 151, "Method", 15, bold=True)
    fig.line(255, 145, 283, 145, "#516579", 1.7, "5 4")
    fig.text(293, 151, f"Standard GRPO mean  {base:.2f}%", 15, MUTED)
    fig.text(1066, 151, "Mean (%) ± SD (pp)", 15, INK, "end", True)
    for t in range(lo, hi+1, tick):
        fig.line(sx(t), 170, sx(t), 561)
        fig.text(sx(t), 590, f"{t}%", 15, MUTED, "middle")
    fig.line(sx(base), 170, sx(base), 561, "#516579", 1.6, "5 4")
    for i, (method, s) in enumerate(zip(rows, summaries)):
        y = 208 + 79*i
        name, color = METHODS[method][:2]
        avg, sd = s[4:6]
        fig.text(48, y+6, name, 18, color, bold=True)
        # 纵向错开各 Seed，重合的准确率也可以辨认；横坐标始终保持真实数值。
        for j, v in enumerate(s[:4]):
            fig.dot(sx(v), y-22+6*j, 4.7, color)
        bar_y = y+13
        fig.line(sx(avg-sd), bar_y, sx(avg+sd), bar_y, color, 3)
        for v in (avg-sd, avg+sd):
            fig.line(sx(v), bar_y-6, sx(v), bar_y+6, color, 2.4)
        fig.dot(sx(avg), bar_y, 7.7, color, width=1.8)
        fig.text(1066, y+6, f"{avg:.2f} ± {sd:.2f}", 18, INK, "end", True)
        if i < len(rows)-1:
            fig.line(48, y+39, 1068, y+39, "#EDF1F4")
    fig.text(546, 626, "Validation accuracy", 16, MUTED, "middle")
    return fig.xml()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=Path("results/grpo_standard_v2"),
                        help="EXP-004 标准 GRPO 目录，直接包含 seed_0 等子目录")
    parser.add_argument("--lr-dir", type=Path,
                        help="EXP-005 目录，包含两个学习率子目录，默认 results/exp005_lr")
    parser.add_argument("--variants-dir", type=Path, default=Path("results/exp007_on_policy"),
                        help="EXP-007 目录，包含四个算法子目录")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/exp005_exp007"),
                        help="图片和表格的输出目录")
    parser.add_argument("--only", choices=("005", "007", "all"), default="all",
                        help="只生成指定实验的图表，默认生成全部")
    args = parser.parse_args()

    # 全部校验通过后再写入；同名文件若内容不同，保留旧文件并提示更换输出目录。
    rewards, accuracy = load_data(args)
    files = {}
    if rewards:
        files["fig1_lr_final_reward.svg"] = lr_final(rewards)
        files["fig2_lr_reward_curves.svg"] = curves(rewards, by_method=False)
    if accuracy:
        files["fig3_on_policy_accuracy_curves.svg"] = curves(accuracy, by_method=True)
        files["fig4_on_policy_final_accuracy.svg"] = method_final(accuracy)
    for tag, title, head, rows, digits in tables(rewards, accuracy):
        markdown, raw_csv = render_table(title, head, rows, digits)
        files[tag + ".md"] = markdown
        files[tag + ".csv"] = raw_csv
        print("\n" + markdown)

    out = args.out_dir
    for name, text in files.items():
        path = out / name
        if path.exists():
            require(path.read_bytes() == text.encode("utf-8"), path,
                    "已存在且内容不同，未覆盖。请用 --out-dir 选择其他目录")
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        path = out / name
        if not path.exists():
            with path.open("x", encoding="utf-8", newline="\n") as f:
                f.write(text)
    print(f"图表就绪  {out.resolve()}")
    for name in files:
        print(f"  {name}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"未完成  {exc}") from None
