
from pathlib import Path
import random
import time

from cs336_basics.tokenizer import Tokenizer


# ==================================================
# 1. 实验配置
# ==================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

TOKENIZER_DIR = DATA_DIR / "tinystories_bpe_10000"

TINY_PATH = DATA_DIR / "TinyStoriesV2-GPT4-valid.txt"
OWT_PATH = DATA_DIR / "owt_valid.txt"

END_TOKEN = "<|endoftext|>"
SPECIAL_TOKENS = [END_TOKEN]

NUM_DOCUMENTS = 10
SEED = 42


# ==================================================
# 2. 流式读取文档
# ==================================================

def iter_documents(path, chunk_size=1024 * 1024):

    buffer = ""
    first_document = True

    with open(path, "r", encoding="utf-8", newline="") as f:

        while True:
            chunk = f.read(chunk_size)

            if not chunk:
                break

            buffer += chunk

            # 根据特殊 Token 划分文档
            parts = buffer.split(END_TOKEN)

            for doc in parts[:-1]:

                # 跳过首段，避免抽到文件开头的残缺文档
                if first_document:
                    first_document = False
                    continue

                if doc.strip():
                    yield doc

            # 保留尚未读取完整的文档
            buffer = parts[-1]

    # 不返回最后的残留文本，避免抽到不完整文档


# ==================================================
# 3. 随机抽取文档（Reservoir Sampling）
#    Reservoir Sampling（蓄水池抽样）
# ==================================================

def sample_documents(path, k=10, seed=42):

    rng = random.Random(seed)
    reservoir = []
    count = 0

    for doc in iter_documents(path):

        count += 1

        if len(reservoir) < k:
            reservoir.append(doc)

        else:
            j = rng.randrange(count)

            if j < k:
                reservoir[j] = doc

    return reservoir, count


# ==================================================
# 4. 计算压缩比和编码吞吐量
# ==================================================

def evaluate_tokenizer(tokenizer, documents):

    # 统计原始 UTF-8 字节数
    total_bytes = sum(
        len(doc.encode("utf-8"))
        for doc in documents
    )

    total_tokens = 0

    # 仅测量 Tokenizer 编码耗时
    start_time = time.perf_counter()

    for doc in documents:
        ids = tokenizer.encode(doc)
        total_tokens += len(ids)

    elapsed_time = time.perf_counter() - start_time

    # 计算压缩比和吞吐量
    compression_ratio = total_bytes / total_tokens
    throughput = total_bytes / elapsed_time

    return {
        "total_bytes": total_bytes,
        "total_tokens": total_tokens,
        "elapsed_time": elapsed_time,
        "compression_ratio": compression_ratio,
        "throughput": throughput
    }


# ==================================================
# 5. 执行实验
# ==================================================

def main():

    # --------------------------------------------------
    # 5.1 加载 TinyStories Tokenizer
    # --------------------------------------------------

    tokenizer = Tokenizer.from_files(
        vocab_filepath=str(TOKENIZER_DIR / "vocab.pkl"),
        merges_filepath=str(TOKENIZER_DIR / "merges.pkl"),
        special_tokens=SPECIAL_TOKENS
    )

    datasets = {
        "TinyStories": TINY_PATH,
        "OpenWebText": OWT_PATH
    }

    results = {}

    # --------------------------------------------------
    # 5.2 抽样并测量编码性能
    # --------------------------------------------------

    for name, path in datasets.items():

        print(f"\n===== Dataset: {name} =====", flush=True)

        documents, count = sample_documents(
            path,
            k=NUM_DOCUMENTS,
            seed=SEED
        )

        result = evaluate_tokenizer(tokenizer, documents)
        results[name] = result

        print(f"Eligible documents: {count}")
        print(f"Sampled documents: {len(documents)}")
        print(f"Total bytes: {result['total_bytes']}")
        print(f"Total tokens: {result['total_tokens']}")
        print(f"Encoding time: {result['elapsed_time']:.6f} seconds")
        print(f"Compression ratio: {result['compression_ratio']:.4f} bytes/token")
        print(f"Encoding throughput: {result['throughput']:.2f} bytes/second")

    # --------------------------------------------------
    # 5.3 比较跨领域压缩比
    # --------------------------------------------------

    tiny_ratio = results["TinyStories"]["compression_ratio"]
    owt_ratio = results["OpenWebText"]["compression_ratio"]

    print("\n===== Cross-Domain Compression Ratio Comparison =====")

    print(f"TinyStories Compression ratio: {tiny_ratio:.4f} bytes/token")
    print(f"OpenWebText Compression ratio: {owt_ratio:.4f} bytes/token")

    relative_change = (owt_ratio / tiny_ratio - 1) * 100

    print(f"Relative change: {relative_change:.2f}%")

    # --------------------------------------------------
    # 5.4 估算 The Pile 编码时间
    # --------------------------------------------------

    pile_bytes = 825 * 10**9

    print("\n===== Estimated Encoding Time for The Pile =====")

    for name, result in results.items():

        estimated_seconds = pile_bytes / result["throughput"]
        estimated_hours = estimated_seconds / 3600
        estimated_days = estimated_hours / 24

        print(f"\nEstimate based on {name} throughput:")
        print(f"Estimated time: {estimated_hours:.2f} hours")
        print(f"Estimated time: {estimated_days:.2f} days")


if __name__ == "__main__":
    main()
