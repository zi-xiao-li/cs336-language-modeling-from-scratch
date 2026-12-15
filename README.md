# Stanford CS336 — Language Modeling from Scratch

本仓库记录 Stanford CS336（Spring 2026）的个人学习与实践，涵盖从零实现语言模型、预训练、超参数优化、架构消融及后训练（Post-training）。

## 作业列表（Assignments）

| 作业 | 状态 | 项目文档 |
|---|---|---|
| Assignment 1: Basics | 已完成 TinyStories 主线（2026-12-15） | [A1 README](./a1/README.md) |
| Assignment 5: Alignment | 计划中 | 尚未开始 |

## Assignment 1: Basics

### 实现内容（Implementation）

基于 PyTorch 从零实现 Decoder-only Transformer 语言模型及其训练与推理流程：

- **Tokenizer**：字节级 BPE、GPT-2 正则预分词、特殊 Token 处理、多进程预处理、Pair Counts 增量更新、编码与解码、流式编码。
- **Model**：Linear、Embedding、RMSNorm、RoPE、Causal Multi-Head Self-Attention、SwiGLU、Transformer Block。
- **Training**：Cross-Entropy、AdamW、Linear Warmup、Cosine Learning Rate Schedule、Gradient Clipping、内存映射数据加载、Checkpoint 管理。
- **Inference**：自回归文本生成、Greedy Decoding、Temperature Scaling、Top-p Sampling 和 EOS 停止机制。
- **Experiments**：使用 SwanLab 跟踪训练指标，完成学习率搜索、稳定性分析、Batch Size 与显存/吞吐量测试，以及四组架构消融实验。

### 核心实验成果（Results）

在 AutoDL NVIDIA RTX 5090（32 GB）上完成 TinyStories 语言模型训练。选定的 Baseline 使用 Pre-Norm、RMSNorm、RoPE 和 SwiGLU。

| 指标 | 结果 |
|---|---:|
| BPE Vocabulary Size | 10,000 |
| Model Parameters | 22,696,448（约 22.70M） |
| Transformer Layers | 4 |
| Context Length | 256 |
| Training Tokens（累计处理量） | 327.68M |
| Training Steps | 40,000 |
| Batch Size | 32 |
| Maximum Learning Rate | 1e-3 |
| Final Validation Loss | **1.3339** |
| Final Validation Perplexity | **3.7958** |
| 最终评估时累计耗时 | 2,062.96 s |

主要实验结论：

- 在本次学习率搜索范围内，最大 LR=1e-3 取得最低的最终 Validation Loss。
- 固定约 327.68M Token 的训练预算时，BS=32 的最终 Validation Loss 最低，BS=64 的正式训练耗时最短；BS=240 在正式训练中发生 OOM，改用 BS=224。
- 相比选定 Baseline，No-RMSNorm、Post-Norm、NoPE 和普通 SiLU FFN 组的最终 Validation Loss 均更高。No-RMSNorm 完成组采用较低学习率，且消融组与 Baseline 的评估抽样数不同，因此不将全部差异归因于单一架构变量。
- 使用训练后的 Checkpoint 成功生成 212 个正文 Token，随后遇到 EOS 正常终止。

详细实验配置、结果、局限和复现方式见 [A1 README](./a1/README.md)。原始生成样本见 [generated_text.txt](./a1/outputs/generated_text.txt)，训练曲线见 [SwanLab 实验项目](https://swanlab.cn/@zi-xiao-li/CS336-A1)。

### 测试情况（Testing）

| 测试范围 | 验证情况 |
|---|---|
| BPE Training | 3 passed |
| Tokenizer | 24 passed，1 xfailed |
| Transformer 与 NN Utils | 13 个不同专项测试已有通过记录 |
| 训练组件、Data Loader 与 Checkpointing | 相关专项测试通过 |
| 端到端训练与文本生成 | CPU Smoke Test、GPU 正式训练与采样生成通过 |

以上为各阶段的实际验证记录，并非一次完整测试套件的运行结果；最终完整 pytest 回归及部分解码分支、恢复训练整合流程尚未独立验证。

### 实现记录（Notes）

- 在官方作业代码基础上实现核心算法，并保留原有测试接口和许可证。
- 采用低资源策略完成 TinyStories 主线，未开展 OpenWebText 32K BPE 训练、完整 OpenWebText 序列化与预训练，未参与 Leaderboard。
- 仓库保留源代码、依赖配置、测试、实验脚本和代表性生成结果；大型数据集、模型权重、虚拟环境及原始运行日志不纳入版本控制。

## Assignment 5: Alignment

### 学习计划（Planned Topics）

- Supervised Fine-Tuning（SFT）
- Reinforcement Learning from Human Feedback（RLHF）
- Proximal Policy Optimization（PPO）
- Direct Preference Optimization（DPO）
- Group Relative Policy Optimization（GRPO）
- LLM Post-training 与 Model Alignment
- Model Evaluation

以上为个人后训练学习计划，不代表 A5 已实现或已完成这些算法。

## 技术栈（Tech Stack）

Python · PyTorch · NumPy · regex · einops · jaxtyping · uv · Pytest · SwanLab · Git / GitHub · Linux / WSL · CUDA

## 课程资源（References）

- [CS336 Official Website](https://cs336.stanford.edu/)
- [CS336 GitHub Repository](https://github.com/stanford-cs336)

## 说明（Note）

本仓库为个人学习与实验记录，非 Stanford 官方课程仓库。作业代码基于 Stanford CS336 官方提供的课程材料进行实现，并包含个人代码优化、中文项目文档及实验结果。
