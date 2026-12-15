from pathlib import Path
import pickle
import time

from cs336_basics.train_bpe import train_bpe


# ==================================================
# 1. 实验配置
# ==================================================

# 获取 A1 作业根目录
ROOT = Path(__file__).resolve().parents[1]

# TinyStories 训练数据
DATA_PATH = ROOT / "data" / "TinyStoriesV2-GPT4-train.txt"

# 实验结果保存目录
OUTPUT_DIR = ROOT / "data" / "tinystories_bpe_10000"

# BPE 参数
VOCAB_SIZE = 10_000
SPECIAL_TOKENS = ["<|endoftext|>"]

# ==================================================
# 2. 执行 BPE 训练
# ==================================================

def main():

    # 创建实验结果保存目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Starting BPE training...", flush=True)

    # 记录训练开始时间
    start_time = time.perf_counter()

    # 调用 BPE 训练函数
    vocab, merges = train_bpe(
        input_path=str(DATA_PATH),
        vocab_size=VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS
    )

    # 计算训练总耗时
    elapsed_time = time.perf_counter() - start_time

    # ==================================================
    # 3. 序列化词表和合并规则
    # ==================================================

    with open(OUTPUT_DIR / "vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)

    with open(OUTPUT_DIR / "merges.pkl", "wb") as f:
        pickle.dump(merges, f)

    # ==================================================
    # 4. 输出实验结果
    # ==================================================

    print(f"Vocabulary size: {len(vocab)}")
    print(f"Number of merges: {len(merges)}")
    print(f"Training time: {elapsed_time:.2f} seconds")
    print(f"Training time: {elapsed_time / 60:.2f} minutes")

    # ==================================================
    # 5. 分析最长 Token
    # ==================================================

    # 根据字节长度找到最长的 Token
    longest_id, longest_token = max(
        vocab.items(),
        key=lambda item: len(item[1])
    )

    # 将 bytes 解码为可读文本
    longest_text = longest_token.decode(
        "utf-8", errors="replace"
    )

    # 输出最长 Token 的相关信息
    print(f"Longest token ID: {longest_id}")
    print(f"Longest token (bytes): {longest_token!r}")
    print(f"Longest token (text): {longest_text!r}")
    print(f"Longest token length: {len(longest_token)} bytes")


if __name__ == "__main__":
    main()
