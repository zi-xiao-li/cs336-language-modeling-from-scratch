# CS336 作业 1：基础（Basics）

基于 Stanford CS336 — Language Modeling from Scratch 官方作业框架，从零实现一个 Decoder-only Transformer 语言模型，并在 TinyStories 数据集上完成从 BPE 分词、数据预处理、模型预训练到自回归文本生成的端到端流程。

**项目状态：TinyStories 主线已完成（2026-12-15，低资源策略）。**

- 模型规模：22.70M 参数（22,696,448）
- 累计训练量：327.68M Tokens
- 最终 Validation Loss：**1.3339**；Perplexity：**3.7958**
- 完成学习率搜索、训练稳定性分析、Batch Size 性能测试及四组架构消融实验。

课程说明：[Assignment 1 指导文档](./cs336_assignment1_basics.pdf) · [CS336 课程官网](https://cs336.stanford.edu/) · [SwanLab 实验项目](https://swanlab.cn/@zi-xiao-li/CS336-A1)

## 实现内容（Implementation）

| 模块 | 核心实现 |
|---|---|
| Tokenizer | Byte-level BPE、GPT-2 正则预分词、特殊 Token、多进程预分词、增量 Pair Counts、流式编码与解码 |
| Transformer LM | Linear、Embedding、RMSNorm、RoPE、Causal Multi-Head Self-Attention、SwiGLU、Residual Connections、LM Head |
| Training | 数值稳定的 Cross-Entropy、AdamW、Linear Warmup、Cosine Decay、Gradient Clipping |
| Data & Checkpoint | `uint16` 数据序列化、NumPy Memory Mapping、随机 Batch 采样、模型与优化器状态保存和加载 |
| Decoding | Autoregressive Generation、Greedy Decoding、Temperature Scaling、Top-p Sampling、EOS 终止 |
| Experiments | SwanLab 指标跟踪、可配置训练入口、显存与吞吐量测试、超参数对比和架构消融 |

核心模型与训练组件使用 PyTorch 基础张量操作和自定义 `nn.Module` 实现，结合 `einops` 进行张量运算，并通过 `jaxtyping` 标注 Tensor Shape。

## 项目结构（Project Structure）

```text
a1/
├── cs336_basics/
│   ├── train_bpe.py                 # BPE 训练
│   ├── tokenizer.py                 # 编码、解码与流式编码
│   ├── run_tinystories.py           # TinyStories BPE 实验
│   ├── run_tokenizer_experiments.py # 分词器对比实验
│   ├── serialize_tinystories.py     # 数据序列化
│   ├── nn.py                        # Transformer、Loss、文本生成
│   ├── optimizer.py                 # AdamW、学习率调度、梯度裁剪
│   ├── data.py                      # Batch 采样与 Checkpoint
│   └── run_sgd_experiment.py        # SGD 学习率实验
├── scripts/
│   ├── run_lr_sweep_full.sh
│   ├── run_lr_stability_full.sh
│   ├── benchmark_batch_size.py
│   ├── run_training_batch_size.py
│   ├── run_batch_size_sweep.sh
│   ├── run_batch_size_224.sh
│   └── run_generation.py
├── tests/                          # 官方单元测试与 Adapter
├── outputs/generated_text.txt      # 实际生成样本
├── run_training.py                 # 主训练入口
├── pyproject.toml
├── uv.lock
├── LICENSE
└── README.md
```

以上为主要公开文件，省略其余官方课程文件。本地数据、模型权重、虚拟环境和原始运行日志不纳入 Git。

## 实验结果（Experiments）

### 1. BPE 分词与数据处理

| 指标 | 实测结果 |
|---|---:|
| Vocabulary Size | 10,000 |
| BPE Merges | 9,743 |
| BPE Training Time | 273.85 s |
| Maximum RSS | 1.503 GiB |
| Training Dataset Tokens | 541,229,169 |
| Validation Dataset Tokens | 5,465,880 |

通过并行预分词和增量更新 Pair Counts 减少重复计算；使用流式编码将 TinyStories 训练集和验证集序列化为 `uint16` NumPy 数组，再使用内存映射按需加载。Maximum RSS 为该次运行记录的指标，不代表所有并行进程的总峰值内存。

### 2. Baseline 模型与训练配置

正式训练使用 AutoDL 单张 NVIDIA GeForce RTX 5090（32 GB），本地开发与测试使用 WSL Ubuntu。

| Parameter | Value |
|---|---|
| Architecture | Decoder-only, Pre-Norm, RMSNorm, RoPE, SwiGLU |
| Vocabulary Size | 10,000 |
| Context Length | 256 |
| Layers / Attention Heads | 4 / 16 |
| d_model / d_ff | 512 / 1344 |
| Parameters | 22,696,448 |
| Batch Size / Training Steps | 32 / 40,000 |
| Training Tokens | 327,680,000 |
| Optimizer | AdamW, betas=(0.9, 0.999), eps=1e-8, weight decay=0.01 |
| Max / Min Learning Rate | 1e-3 / 1e-4 |
| Warmup / Cosine Cycle | 100 / 40,000 steps |
| Max Gradient Norm / Seed | 1.0 / 42 |
| Evaluation | 每 1,000 steps，20 个 Batch（每组 32 条序列） |

最终评估 Train Loss 为 1.3400，Validation Loss 为 1.3339，PPL 为 3.7958；最低抽样 Validation Loss 为 1.3238（37,000 step）。最终评估时累计耗时 2,062.96 s（约 34.4 min）。训练 Token 数为累计处理量，而非去重后的语料规模。

[Baseline 完整实验曲线](https://swanlab.cn/@zi-xiao-li/CS336-A1/runs/6s1w5dw1)

### 3. 学习率搜索与稳定性（Learning Rate）

各组从头训练，保持模型、Batch Size、随机种子及计划训练步数一致；最小学习率设为最大学习率的 0.1 倍。

| Max LR | 最终 Validation Loss | PPL | 状态 |
|---:|---:|---:|---|
| 1e-4 | 1.5433 | 4.6800 | Completed |
| 3e-4 | 1.3959 | 4.0387 | Completed |
| **1e-3** | **1.3339** | **3.7958** | Completed |
| 3e-3 | 1.9105 | 6.7568 | Completed |
| 1e-2 | 2.1367 | 8.4712 | Completed |
| 3e-2 | 2.9932 | 19.9496 | Completed |
| 1e-1 | 3.7009 | 40.4838 | Completed |
| 3e-1 | 4.0458 | 57.1559 | Completed |
| 1.0 | — | — | 2,000 step 评估时 PPL 数值溢出 |

在本次搜索范围和训练预算内，最大 LR=1e-3 的最终 Validation Loss 最低。更高学习率导致收敛效果下降；LR=1.0 的运行在 `math.exp(valid_loss)` 处发生 `OverflowError`，未完成正式训练。

### 4. Batch Size、显存与吞吐量

短程 Benchmark 测量显存峰值及训练吞吐量：

| Batch Size | Peak Allocated (GiB) | Peak Reserved (GiB) | Throughput (tokens/s) |
|---:|---:|---:|---:|
| 32 | 3.99 | 4.26 | 161,760 |
| 64 | 7.72 | 8.33 | **179,158** |
| 128 | 15.15 | 16.49 | 175,475 |
| 192 | 22.60 | 24.66 | 173,380 |
| 224 | 26.31 | 28.73 | 173,223 |
| 240 | 28.17 | 30.72 | 173,820 |
| 248 | — | — | OOM |

固定约 327.68M Training Tokens 的正式训练结果（复用 BS=32 Baseline）：

| Batch Size | 最终 Validation Loss | PPL | 累计耗时 (s) |
|---:|---:|---:|---:|
| 1 | 1.4103 | 4.0971 | 61,970.95 |
| **32** | **1.3339** | **3.7958** | 2,062.96 |
| **64** | 1.3453 | 3.8393 | **1,871.80** |
| 128 | 1.3671 | 3.9240 | 1,909.15 |
| 224 | 1.4170 | 4.1248 | 1,931.02 |
| 240 | — | — | OOM，未完成 |

BS=32 的最终验证损失最低，BS=64 的完整训练累计耗时最短（较 Baseline 减少约 9.3%）。BS=240 虽通过短程测试，但正式训练时发生 CUDA OOM，因此替换为 BS=224。较大 Batch Size 的吞吐量收益逐渐饱和，且固定 Token 预算下会减少参数更新次数。各组未单独重新搜索最优学习率。

### 5. 架构消融（Ablation Study）

| Architecture | Max LR | 最终 Validation Loss | PPL |
|---|---:|---:|---:|
| **Baseline** | 1e-3 | **1.3339** | **3.7958** |
| No-RMSNorm | 3e-4 | 1.4448 | 4.2408 |
| Post-Norm | 1e-3 | 1.3951 | 4.0355 |
| NoPE（移除 RoPE） | 1e-3 | 1.4285 | 4.1725 |
| SiLU FFN（替代 SwiGLU） | 1e-3 | 1.3669 | 3.9233 |

- **RMSNorm：** 移除归一化后，LR=1e-3 的运行在评估时发生数值溢出；降低至 3e-4 后完成训练。相同 LR=3e-4 的 RMSNorm 参考组最终 Validation Loss 为 1.3959。
- **Normalization Position：** Post-Norm 正常完成训练，但最终 Validation Loss 高于 Pre-Norm。
- **Position Embedding：** 移除 RoPE 后参数量不变，但最终 Validation Loss 上升。
- **FFN：** 将 SwiGLU 替换为普通 SiLU FFN，并将 d_ff 从 1344 调整为 2048，使参数量接近（22,827,520，较 Baseline 增加约 0.58%）；SwiGLU 的最终 Validation Loss 更低。

上述结果表明，在本次配置下保留 Pre-Norm、RMSNorm、RoPE 和 SwiGLU 的 Baseline 效果较好。消融组每次评估使用 10 个 Batch，历史 Baseline 为 20 个；No-RMSNorm 完成组另有学习率差异，SiLU 组参数量也略有差异。结果来自单次运行，不代表统计显著性或一般性架构优劣。

### 6. 文本生成（Text Generation）

使用训练后的 Baseline Checkpoint，Temperature=0.8、Top-p=0.9、Max New Tokens=256。模型生成 212 个正文 Token 后遇到 `<|endoftext|>` 并正常停止。

实际生成样本节选（未经人工润色）：

> Once upon a time, in a big green forest, there lived a little bunny named Bop. Bop loved to play with his friends. They would run, jump, and laugh all day long. Bop had a best friend named Squash. They played together all the time.

[完整生成文本](./outputs/generated_text.txt)

生成结果具有基本的儿童故事结构与可读性，但仍出现人物名称不一致、指代错误和不完整句子。模型容量、训练数据及解码参数均可能影响生成质量；本次仅运行一组采样配置，未开展解码参数对比实验。

## 环境配置（Setup）

### 环境（Environment）

使用 Python、PyTorch、NumPy、einops、jaxtyping、regex、SwanLab、pytest 和 uv。使用 [uv](https://github.com/astral-sh/uv#installation) 管理项目依赖，保留 `pyproject.toml` 与 `uv.lock`。

以下命令均在 `a1/` 目录下执行。新环境可使用 `uv sync` 安装依赖，并按实际 CPU/GPU 环境配置兼容的 PyTorch；GPU 训练前需确认 CUDA 可用。训练和实验脚本命令假设已激活项目虚拟环境。

### 下载数据（Download Data）

```bash
mkdir -p data
wget -P data https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget -P data https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
```

OpenWebText 子集为可选数据（本项目不进行 OWT 全量分词器训练或语言模型预训练）：

```bash
wget -P data https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
wget -P data https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip data/owt_train.txt.gz data/owt_valid.txt.gz
```

### 训练 Tokenizer 与序列化

```bash
python -u -m cs336_basics.run_tinystories
python -u -m cs336_basics.serialize_tinystories --full
```

对应产物：`data/tinystories_bpe_10000/{vocab,merges}.pkl` 与 `data/tokenized_tinystories/tinystories_{train,valid}.npy`。如果已有对应产物，不需要重新生成；BPE 脚本可能覆盖已有词表，序列化脚本会拒绝覆盖已有输出。

### 复现 Baseline 训练

若使用 SwanLab 云端记录，先在自己的环境中配置 SwanLab 账号。以下命令根据已完成 Baseline 的实际运行配置整理；执行前应确保数据文件存在，且不会覆盖需要保留的 Checkpoint。

```bash
python -u run_training.py \
    --device cuda --batch-size 32 --context-length 256 \
    --vocab-size 10000 --num-layers 4 --d-model 512 --num-heads 16 \
    --d-ff 1344 --rope-theta 10000 --ffn-type swiglu --norm-position pre \
    --max-iters 40000 --lr-max 1e-3 --lr-min 1e-4 \
    --warmup-iters 100 --cosine-cycle-iters 40000 \
    --beta1 0.9 --beta2 0.999 --eps 1e-8 --weight-decay 0.01 \
    --max-grad-norm 1.0 --seed 42 \
    --eval-interval 1000 --eval-iters 20 --log-interval 100 \
    --save-interval 5000 --swanlab-mode cloud \
    --experiment-name lr-1e-3-327m \
    --checkpoint checkpoints/lr-1e-3-327m.pt
```

### 运行对比实验

```bash
bash scripts/run_lr_sweep_full.sh
bash scripts/run_lr_stability_full.sh
bash scripts/run_batch_size_sweep.sh
bash scripts/run_batch_size_224.sh
```

这些脚本会启动正式训练，包含曾发生异常的高 LR 或大 Batch Size 组，耗时及显存开销较大。运行前根据需要选择实验，不必依次执行所有脚本。显存与吞吐量测试可通过 `PYTHONPATH=. python scripts/benchmark_batch_size.py --help` 查看可用参数。

### 文本生成

```bash
PYTHONPATH=. python -u scripts/run_generation.py
```

需要与 Baseline 对应的 `checkpoints/lr-1e-3-327m.pt`、`data/tinystories_bpe_10000/vocab.pkl` 和 `merges.pkl`。这些文件不随 Git 仓库分发，需要自行生成或使用已有备份。脚本支持 CPU 或 CUDA，并将生成结果写入 `outputs/generated_text.txt`。

### 运行单元测试（Run Unit Tests）

```bash
uv run pytest
```

历史专项测试记录：BPE Training 3/3 通过；Tokenizer 24 passed、1 xfailed；13 个不同的 Transformer 组件测试已有通过记录；Cross-Entropy、AdamW、学习率调度、梯度裁剪、Data Loader 与 Checkpointing 专项测试通过。最终版本已通过 GPU 正式训练和采样文本生成的端到端验证，但尚未重新运行完整 pytest 测试套件。官方测试通过 [`tests/adapters.py`](./tests/adapters.py) 连接个人实现。

## 实验范围与局限（Limitations）

- 采用低资源策略：完成 TinyStories 主线；跳过 OWT 32K BPE 训练、完整 OWT 数据序列化、双分词器独立对比、OWT 预训练及 Leaderboard。
- 尚未验证主训练脚本中断后的完整恢复训练流程，也未独立验证所有解码分支；未实现 KV Cache。
- 实验结果使用既有终端日志和 SwanLab 记录；未开展多随机种子重复实验或跨实例严格性能对照。当前 README 中的复现命令依据源代码接口和实际配置整理，未在文档更新阶段重新训练验证。

## 说明（Note）

本项目为个人课程学习与实验实现，非 Stanford 官方课程仓库。保留官方作业框架及原始 [LICENSE](./LICENSE)，相关课程资源归原作者所有。
