
import argparse
import os
import struct
import time
from itertools import islice
from pathlib import Path

import numpy as np

from cs336_basics.tokenizer import Tokenizer


# ==================================================
# 1. 实验配置
# ==================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

TOKENIZER_DIR = DATA_DIR / "tinystories_bpe_10000"

TRAIN_PATH = DATA_DIR / "TinyStoriesV2-GPT4-train.txt"
VALID_PATH = DATA_DIR / "TinyStoriesV2-GPT4-valid.txt"

SPECIAL_TOKENS = ["<|endoftext|>"]

UINT16_DTYPE = np.dtype("<u2")
UINT16_MAX = np.iinfo(np.uint16).max

BATCH_SIZE = 262_144
PROGRESS_INTERVAL = 10_000_000


# ==================================================
# 2. 创建可流式写入的 NPY 文件头
# ==================================================

def make_npy_header(token_count: int) -> bytes:

    # 固定数字字段宽度，保证最终更新文件头时长度不变
    shape_field = f"{token_count:>20d}"

    if len(str(token_count)) > 20:
        raise ValueError("Token 数量超过文件头支持的范围")

    header = (
        "{'descr': '<u2', "
        "'fortran_order': False, "
        "'shape': (" + shape_field + ",), }"
    )

    # NPY 文件头需要满足 16-byte 对齐
    padding = (-(10 + len(header) + 1)) % 16

    header = header + " " * padding + "\n"
    header_bytes = header.encode("latin1")

    return (
        b"\x93NUMPY"
        + bytes([1, 0])
        + struct.pack("<H", len(header_bytes))
        + header_bytes
    )


# ==================================================
# 3. 检查 Token ID 是否能够使用 uint16 保存
# ==================================================

def checked_token_ids(token_ids):

    for token_id in token_ids:

        if not isinstance(token_id, int):
            raise TypeError(f"Token ID 类型错误：{type(token_id)}")

        if not 0 <= token_id <= UINT16_MAX:
            raise ValueError(f"Token ID 超出 uint16 范围：{token_id}")

        yield token_id


# ==================================================
# 4. 流式编码并写入 NPY 文件
# ==================================================

def encode_to_npy(
    tokenizer,
    input_path: Path,
    output_path: Path,
    max_lines: int | None = None,
):

    print(f"\n开始处理：{input_path.name}", flush=True)

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        raise FileExistsError(
            f"输出文件已经存在：{output_path}"
        )

    temp_path = output_path.with_name(
        output_path.name + ".tmp"
    )

    if temp_path.exists():
        raise FileExistsError(
            f"临时文件已经存在，请先检查：{temp_path}"
        )

    total_tokens = 0
    next_report = PROGRESS_INTERVAL

    start_time = time.perf_counter()

    try:

        # 打开原始文本
        with open(
            input_path,
            "r",
            encoding="utf-8",
            newline=""
        ) as f:

            # 小规模测试时只读取指定行数
            source = (
                f
                if max_lines is None
                else islice(f, max_lines)
            )

            # 流式生成 Token ID
            token_ids = checked_token_ids( # token_ids：一个迭代器，而不是完整的 Token ID 列表
                tokenizer.encode_iterable(source)
            )

            # 创建临时 NPY 文件
            with open(temp_path, "w+b") as out:

                # 先写入占位文件头
                initial_header = make_npy_header(0)

                out.write(initial_header)

                data_offset = out.tell()

                while True:

                    # 每次最多生成一个 batch 的 Token ID
                    batch = np.fromiter(
                        islice(token_ids, BATCH_SIZE),
                        dtype=UINT16_DTYPE
                    )

                    if batch.size == 0:
                        break

                    # 将当前 batch 直接写入磁盘
                    batch.tofile(out)

                    total_tokens += batch.size

                    # 定期报告进度
                    if total_tokens >= next_report:

                        elapsed = (
                            time.perf_counter() - start_time
                        )

                        print(
                            f"已处理 {total_tokens:,} Tokens，"
                            f"耗时 {elapsed:.1f} 秒",
                            flush=True
                        )

                        next_report += PROGRESS_INTERVAL

                # 更新文件头中的实际 Token 数量
                final_header = make_npy_header(total_tokens)

                if len(final_header) != len(initial_header):
                    raise RuntimeError("NPY 文件头长度发生变化")

                out.seek(0)
                out.write(final_header)

                out.flush()
                os.fsync(out.fileno())

        # 编码完成后，正式命名输出文件
        os.replace(temp_path, output_path)

    except BaseException:

        if temp_path.exists():
            temp_path.unlink()

        raise

    elapsed = time.perf_counter() - start_time

    print(f"\n编码完成：{output_path.name}")
    print(f"Token 总数：{total_tokens:,}")
    print(f"编码耗时：{elapsed:.2f} 秒")
    print(f"输出文件大小：{output_path.stat().st_size / 1024**2:.2f} MB")

    return total_tokens, data_offset


# ==================================================
# 5. 验证序列化结果
# ==================================================

def validate_npy(
    output_path: Path,
    expected_tokens: int,
    data_offset: int,
):

    print(f"\n验证文件：{output_path.name}")

    # 使用内存映射方式读取，不一次性加载整个数组
    arr = np.load(
        output_path,
        mmap_mode="r",
        allow_pickle=False
    )

    assert arr.dtype == np.dtype("uint16")
    assert arr.ndim == 1
    assert arr.size == expected_tokens

    min_id = None
    max_id = None

    # 分批检查 Token ID 范围
    for start in range(0, arr.size, BATCH_SIZE):

        batch = arr[start:start + BATCH_SIZE]

        if batch.size == 0:
            continue

        batch_min = int(batch.min())
        batch_max = int(batch.max())

        min_id = (
            batch_min
            if min_id is None
            else min(min_id, batch_min)
        )

        max_id = (
            batch_max
            if max_id is None
            else max(max_id, batch_max)
        )

    # 检查实际文件大小
    expected_size = (
        data_offset + expected_tokens * UINT16_DTYPE.itemsize
    )

    actual_size = output_path.stat().st_size

    assert actual_size == expected_size

    print(f"dtype：{arr.dtype}")
    print(f"shape：{arr.shape}")
    print(f"最小 Token ID：{min_id}")
    print(f"最大 Token ID：{max_id}")
    print(f"文件大小：{actual_size / 1024**2:.2f} MB")

    del arr

    print("验证通过！")


# ==================================================
# 6. 主程序
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--full",
        action="store_true",
        help="处理完整的 TinyStories 数据集"
    )

    parser.add_argument(
        "--max-lines",
        type=int,
        default=1000,
        help="测试模式下读取的最大行数"
    )

    args = parser.parse_args()

    if not args.full and args.max_lines <= 0:
        raise ValueError("--max-lines 必须大于 0")

    # 确定实验模式和输出目录
    if args.full:

        max_lines = None
        output_dir = DATA_DIR / "tokenized_tinystories"

    else:

        max_lines = args.max_lines
        output_dir = DATA_DIR / "tokenized_tinystories_test"

    # 加载已经训练好的 TinyStories Tokenizer
    print("加载 TinyStories Tokenizer...")

    tokenizer = Tokenizer.from_files(
        vocab_filepath=str(TOKENIZER_DIR / "vocab.pkl"),
        merges_filepath=str(TOKENIZER_DIR / "merges.pkl"),
        special_tokens=SPECIAL_TOKENS
    )

    max_vocab_id = max(tokenizer.vocab)

    if max_vocab_id > UINT16_MAX:
        raise ValueError(
            f"词表最大 ID 为 {max_vocab_id}，不能使用 uint16"
        )

    print(f"词表大小：{len(tokenizer.vocab)}")
    print(f"最大 Token ID：{max_vocab_id}")

    datasets = {
        "train": TRAIN_PATH,
        "valid": VALID_PATH
    }

    # 先检查所有输出文件，避免处理到一半才发现重名
    suffix = "_test" if not args.full else ""

    outputs = {
        name: output_dir / f"tinystories_{name}{suffix}.npy"
        for name in datasets
    }

    for output_path in outputs.values():

        if output_path.exists():
            raise FileExistsError(
                f"输出文件已存在：{output_path}"
            )

        if output_path.with_name(
            output_path.name + ".tmp"
        ).exists():
            raise FileExistsError(
                f"临时文件已存在：{output_path}"
            )

    # 分别处理训练集和验证集
    for name, input_path in datasets.items():

        output_path = outputs[name]

        total_tokens, data_offset = encode_to_npy(
            tokenizer=tokenizer,
            input_path=input_path,
            output_path=output_path,
            max_lines=max_lines
        )

        validate_npy(
            output_path=output_path,
            expected_tokens=total_tokens,
            data_offset=data_offset
        )

    print("\nTinyStories 序列化任务全部完成！")


if __name__ == "__main__":
    main()
