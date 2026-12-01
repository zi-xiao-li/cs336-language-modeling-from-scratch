# Stanford CS336 — 2026 年春季课程作业

本仓库用于记录学习斯坦福大学 CS336：从零构建语言模型（Language Modeling from Scratch，Spring 2026）的过程，包括课程作业、代码实现、学习笔记及实验分析。

## 课程资源

- [CS336 课程官网](https://cs336.stanford.edu/)
- [CS336 官方 GitHub 仓库](https://github.com/stanford-cs336)

## 作业进度

| 作业 | 主题 | 完成状态 |
|---|---|---|
| A1 | 基础（Basics） | 进行中 |
| A2 | 系统（Systems） | 计划中 |
| A5 | 对齐（Alignment） | 计划中 |

## Assignment 1：基础（Basics）

### 实现内容

- 实现 UTF-8 字节级编码与解码，理解 Unicode、Byte 和 Token 之间的关系。
- 实现 GPT-2 Pre-tokenization，使用正则表达式对文本进行预分词。
- 初始化 Byte-level Vocabulary，并处理 Special Tokens。
- 实现 Byte Pair Encoding（BPE）训练流程，包括相邻 Token Pair 的频率统计、最优 Pair 选择及 Token 合并。
- 更新预分词单元及 Pair Counts，迭代构建 BPE Vocabulary。
- 对 BPE 训练过程进行增量更新优化，减少重复统计。

### 测试情况

| 测试项目 | 当前结果 |
|---|---|
| BPE Training Speed Test | Passed |
| BPE Training Test | Passed |
| Special Tokens Test | Passed |
| 完整作业测试 | 进行中 |

目前，`tests/test_train_bpe.py` 中的 3 项测试均已通过。完整作业测试仍在进行中，因此上述结果不代表整个 Assignment 1 已全部通过。

### 核心知识点

- Unicode、UTF-8 Encoding 与 Byte-level Representation
- Byte-level Tokenization
- GPT-2 Pre-tokenization 与 Regular Expressions
- Byte Pair Encoding（BPE）算法
- Token Vocabulary 与 Special Tokens
- Pair Frequency Counting 与 Iterative Merging
- Python Bytes、Tuple、List、Dictionary 与 Counter
- Pytest 单元测试与代码调试
- 增量计算与算法性能优化

### 实现记录

- 使用 `uv` 管理 Python 项目环境及依赖。
- 基于课程提供的测试代码验证 BPE 训练逻辑。
- 对 BPE 训练中的 Pair Counts 进行增量更新，减少每轮迭代的重复计算。
- 持续完善 Tokenizer 实现、测试与实验记录。

## 后续作业计划

### Assignment 2：系统（Systems）

计划学习与实践：

- Efficient Language Model Training
- GPU Architecture 与 GPU Memory
- Parallelism Strategies
- Distributed Training
- Memory Optimization
- Training Throughput 与 Computational Efficiency

### Assignment 5：对齐（Alignment）

计划学习与实践：

- Supervised Fine-Tuning（SFT）
- Reinforcement Learning from Human Feedback（RLHF）
- Proximal Policy Optimization（PPO）
- Direct Preference Optimization（DPO）
- Group Relative Policy Optimization（GRPO）
- LLM Post-training 与 Model Alignment
- Model Evaluation

## 技术栈

- Python
- PyTorch
- NumPy
- uv
- Pytest
- Git & GitHub
- Linux / WSL
- CUDA（后续实验按需使用）

## 仓库结构

- `a1/` — Assignment 1：基础（Basics）
- `a2/` — Assignment 2：系统（Systems，计划中）
- `a5/` — Assignment 5：对齐（Alignment，计划中）

## 说明

本仓库为个人学习与实验记录，非 Stanford 官方课程仓库。作业代码基于 Stanford CS336 官方提供的课程材料进行实现，并包含个人代码实践、调试与实验记录。
