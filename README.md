# Stanford CS336 — 2026 年春季课程作业

本仓库用于记录学习 Stanford CS336: Language Modeling from Scratch（Spring 2026）的过程，包括课程作业、代码实现、实验分析及相关学习笔记。

## 作业列表（Assignments）

- **Assignment 1: Basics** — 进行中
- **Assignment 5: Alignment** — 计划中

## Assignment 1: Basics

### 实现内容（Implementation）

- 实现 Byte Pair Encoding（BPE）Tokenizer 的训练算法。
- 实现 GPT-2 Pre-tokenization，使用正则表达式进行文本预分词。
- 实现 UTF-8 字节级编码及 Token Vocabulary 的初始化。
- 实现相邻 Token Pair 的频率统计与合并，构建 BPE Vocabulary。
- 实现 Special Tokens 的处理，确保特殊 Token 不参与普通文本的 BPE 合并。
- 实现并行 Pre-tokenization，利用多进程提高大规模文本的预处理效率。
- 优化 BPE Training，通过增量更新 Pair Counts 减少重复计算。
- 优化预处理流程，降低内存开销，提高训练效率。

### 测试情况（Testing）

| 测试项目 | 结果 |
|---|---|
| BPE Training Speed Test | Passed |
| BPE Training Test | Passed |
| Special Tokens Test | Passed |

以上为 `test_train_bpe.py` 的当前测试结果，完整作业测试仍在进行中。

### 核心收获（Key Learnings）

- Unicode、UTF-8 Encoding 与 Byte-level Tokenization
- Regular Expressions 与 GPT-2 Pre-tokenization
- Byte Pair Encoding（BPE）算法及其实现
- Token Vocabulary 与 Token Merging
- Special Tokens 的处理机制
- Python Multiprocessing 与并行预处理
- Counter、Hash Map 与 Pair Frequency Statistics
- 增量计算与算法复杂度优化
- Python 性能优化与内存管理
- Pytest 单元测试与代码调试

### 实现记录（Notes）

- 在 Stanford CS336 官方作业代码基础上完成个人实现与优化。
- 针对 BPE 训练过程中的重复统计问题，实现增量更新机制，提高训练效率。
- 对 Pre-tokenization 进行并行化处理，以改善大规模文本数据的预处理性能。
- 使用 Pytest 对核心 BPE 训练逻辑及 Special Tokens 处理进行测试。
- 保留不同版本的实现与优化记录，便于比较算法性能及实现方式。

## Assignment 5: Alignment

### 学习计划（Planned Topics）

- Supervised Fine-Tuning（SFT）
- Reinforcement Learning from Human Feedback（RLHF）
- Proximal Policy Optimization（PPO）
- Direct Preference Optimization（DPO）
- Group Relative Policy Optimization（GRPO）
- LLM Post-training 与 Model Alignment
- Model Evaluation

## 技术栈（Tech Stack）

- Python
- PyTorch
- NumPy
- Regex
- uv
- Pytest
- Git & GitHub
- Linux / WSL
- CUDA

## 课程资源（References）

- [CS336 Official Website](https://cs336.stanford.edu/)
- [CS336 GitHub Repository](https://github.com/stanford-cs336)

## 说明（Note）

本仓库为个人学习与实验记录，非 Stanford 官方课程仓库。作业代码基于 Stanford CS336 官方提供的课程材料进行实现，并包含个人代码优化、中文文档及实验记录。
