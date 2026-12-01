# CS336 2025 年春季作业 1：基础（Basics）

有关本次作业的完整说明，请参阅作业指导文档：
[cs336_assignment1_basics.pdf](./cs336_assignment1_basics.pdf)

如果你发现作业说明文档或代码中存在任何问题，欢迎在 GitHub 上提出 Issue，
或者提交包含修复内容的 Pull Request（PR）。

## 环境配置（Setup）

### 环境（Environment）

我们使用 `uv` 管理环境，以确保可复现性、可移植性和易用性。

请在[这里](https://github.com/astral-sh/uv#installation)安装 `uv`（推荐），
或者运行 `pip install uv` / `brew install uv`。

我们建议阅读一些关于如何使用 `uv` 管理项目的内容，
参见[这里](https://docs.astral.sh/uv/guides/projects/#managing-dependencies)
（你不会后悔的！）。

现在，你可以使用以下命令运行仓库中的任何 Python 代码：

```sh
uv run <python_file_path>
```

必要时，`uv` 会自动解析环境依赖并激活相应的环境。

### 运行单元测试（Run unit tests）


```sh
uv run pytest
```

在初始状态下，所有测试都应该因为 `NotImplementedError`（尚未实现错误）而失败。

为了将你自己的代码实现与测试连接起来，请完成
[./tests/adapters.py](./tests/adapters.py) 中的相关函数。

### 下载数据（Download data）

下载 TinyStories 数据集和 OpenWebText 数据集的一个子集。

```sh
mkdir -p data
cd data

wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz

cd ..
```