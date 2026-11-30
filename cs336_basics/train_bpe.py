from collections import Counter
from multiprocessing import Pool
from cs336_basics.pretokenization_example import find_chunk_boundaries
import regex as re


PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""" # GPT-2 预分词正则表达式


def pre_tokenize_chunk(args): # Worker函数

    input_path, start, end, special_tokens = args  # 在同一个 input_path 对应的文件里做 [start: end] 切割，得到 Chunk

    # 1. 读取当前 Chunk
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode(
            "utf-8", errors="ignore"
        )

    # 统一换行符，与 V1 文本模式读取的行为保持一致
    chunk = chunk.replace("\r\n", "\n").replace("\r", "\n")

    # 2. 移除特殊 token
    if special_tokens:
        # 对每个特殊 token 进行正则转义，避免其中的特殊字符被解释为正则语法
        # 再使用 "|" 连接所有特殊 token，表示匹配其中任意一个
        pattern = "|".join(
                    re.escape(token)
                    for token in sorted(special_tokens, key=len, reverse=True) # 将特殊 Token 按长度降序排列
                )
        documents = re.split(pattern, chunk) # 移除特殊 token，并将各个独立的文本片段保存为列表 list[str]
    else:
        documents = [chunk] # list[str]

    # 3. 预分词并统计频率
    counts = Counter()
    for document in documents:
        for match in re.finditer(PAT, document):
            pre_token = match.group()
            bytes_sequence = pre_token.encode("utf-8")
            byte_tuple = tuple(
                            bytes([b]) for b in bytes_sequence
                        )

            counts[byte_tuple] += 1

    # 4. 返回当前 Chunk 的统计结果
    return counts


def train_bpe(
        input_path: str,
        vocab_size:int,
        special_tokens:list[str]
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:

    # ==================================================
    # 1. 词表初始化
    # ==================================================

    vocab = {}
    merges = []

    # 将256个基础字节添加到词表，ID 为 0~255
    for i in range(256):
        vocab[len(vocab)] = bytes([i]) # len(vocab) 作为新 token 的 ID，使 ID 从 0 开始连续增长
        # 字典赋值语法：dictionary[key] = value

    # 添加特殊 token，ID 从 256 开始
    for token in special_tokens:
        vocab[len(vocab)] = token.encode("utf-8")

    # 检查目标词表大小是否合法
    if vocab_size < len(vocab):
        raise ValueError("vocab_size 小于初始词表大小")


    # ==================================================
    # 2. 计算 Chunk 边界
    # ==================================================

    num_processes = 4 # Worker 进程数量
    num_chunks = 8     # 期望划分的 Chunk 数量

    with open(input_path, "rb") as f:
        if "<|endoftext|>" in special_tokens:
            boundaries = find_chunk_boundaries(
                f,
                num_chunks,
                b"<|endoftext|>"
            )
        else:
            # 如果没有指定该特殊 token，则不按它分块
            # f.seek(0, 2) 将指针移动到文件末尾并返回字节位置
            boundaries = [0, f.seek(0, 2)]


    # ==================================================
    # 3. 构建任务并执行并行预分词
    # ==================================================

    # 将每个 Chunk 所需要的参数打包为一个元组
    # tasks 的每个元素对应一次 Worker 函数调用
    tasks = [
        (input_path, start, end, special_tokens)
        for start, end in zip(boundaries[:-1], boundaries[1:])
    ]

    # 如果只有一个 Chunk，则直接执行，避免创建进程池的开销
    if len(tasks) <= 1:
        results = [pre_tokenize_chunk(task) for task in tasks]
    else:
        # 创建进程池，将任务分配给多个 Worker
        # Worker 数量不超过实际 Chunk 任务数量
        with Pool(processes=min(num_processes, len(tasks))) as pool:
            # 并行执行所有 Chunk 的预分词任务
            # results 为各个 Chunk 返回的 Counter 组成的列表
            results = pool.map(pre_tokenize_chunk, tasks)


    # ==================================================
    # 4. 汇总所有 Chunk 的 pre-token 频率
    # ==================================================

    # 创建全局 Counter
    pre_token_counts = Counter()

    # 遍历每个 Chunk 返回的局部 Counter
    for counts in results:
        # 将局部 Counter 的频率累加到全局 Counter
        # 相同的 key 会累加，而不是覆盖
        pre_token_counts.update(counts)


    # ==================================================
    # 5. BPE迭代合并
    # ==================================================

    while len(vocab) < vocab_size: # vocab_size: 最终词表的最大大小

        # --------------------------------------------------
        # 5.1 统计相邻token对的频率
        # --------------------------------------------------

        pair_counts = Counter()

        for tokens, freq in pre_token_counts.items():
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i+1])
                # 累加该相邻 token 对的出现频率
                # 由于整个 pre-token 出现了 freq 次，
                # 因此其中每个相邻 token 对的计数应增加 freq，而不是 1
                pair_counts[pair] += freq

        # 如果计数器为空，说明不存在可继续合并的相邻 token 对
        # 即使尚未达到目标词表大小，也提前结束 BPE 训练，退出 while 循环
        if not pair_counts:
            break

        # --------------------------------------------------
        # 5.2 选择最高频token对（nums: 1）
        # --------------------------------------------------

        best_pair = max(
            pair_counts, # 遍历 Counter 中的所有 key，即相邻 token 对
            # 指定比较规则：
            # 优先比较 pair_counts[pair]，即 token 对的出现频率
            # 如果频率相同，则比较 pair 本身的字典序
            key=lambda pair: (pair_counts[pair], pair)
        )

        # best_pair 为最终选中的 token 对
        # 数据类型：tuple[bytes, bytes]
        # 例如：(b'o', b'w')

        # --------------------------------------------------
        # 5.3 更新词表和合并规则
        # --------------------------------------------------

        # 拼接两个 bytes 对象，生成新的 token
        new_token = best_pair[0] + best_pair[1]

        # 为新 token 分配 ID，并加入词表
        # 词表大小增加 1，原有 token 保留
        vocab[len(vocab)] = new_token

        # 将本次合并规则追加到列表末尾，保留合并顺序
        merges.append(best_pair) # merges 数据类型：list[tuple[bytes, bytes]]

        # --------------------------------------------------
        # 5.4 更新所有pre_token序列
        # --------------------------------------------------

        # 创建新的 Counter，用于保存合并后的 token 序列及其频率
        new_pre_token_counts = Counter()

        # 遍历原来的所有 pre-token 序列及其出现频率
        for tokens, freq in pre_token_counts.items():
            # 保存当前序列合并后的结果
            new_tokens = [] # list形式是为了append
            i = 0
            while i < len(tokens):
                if (
                    i < len(tokens) - 1
                    and (tokens[i], tokens[i + 1]) == best_pair
                ):
                    # 匹配成功：将两个 token 合并后的新 token 加入列表
                    new_tokens.append(new_token)
                    # 两个 token 已经合并，跳过这两个位置
                    i += 2
                else:
                    # 匹配失败：保留当前 token
                    new_tokens.append(tokens[i])
                    # 只向后移动一个位置，继续检查
                    i += 1

            # 将合并后的列表转换为元组，作为 Counter 的 key
            # 累加原始序列的出现频率，避免相同结果被覆盖
            new_pre_token_counts[tuple(new_tokens)] += freq

        # 用合并后的序列及其频率，替换旧的统计结果
        pre_token_counts = new_pre_token_counts

    # ==================================================
    # 6. 返回词表与合并规则
    # ==================================================

    return vocab, merges
