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

    num_processes = 2 # Worker 进程数量
    num_chunks = 64     # 期望划分的 Chunk 数量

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

    # ==================================================
    # 4. 汇总所有 Chunk 的 pre-token 频率
    # ==================================================

    # 创建全局 Counter
    pre_token_counts = Counter()

    if len(tasks) <= 1:
        # 只有一个 Chunk 时，直接执行
        for task in tasks:
            counts = pre_tokenize_chunk(task)
            pre_token_counts.update(counts)
            del counts

    else:
        # 使用进程池并行处理 Chunk
        with Pool(processes=min(num_processes, len(tasks))) as pool:

            # 流式汇总：
            # 每完成一个 Chunk，就立即汇总其统计结果
            # 如果到最后才汇总 Chunk 然后更新 pre_token_counts
            # 汇总过程中，8 个局部 Counter 和全局 pre_token_counts 会同时占用内存
            # 最后的 del results 虽然可以释放局部 Counter，但不能降低汇总过程中的内存峰值
            for counts in pool.imap_unordered( # imap_unordered(): 按任务完成情况逐个获取结果
                pre_tokenize_chunk,
                tasks,
                chunksize=1
            ):
                pre_token_counts.update(counts)

                # 释放当前 Chunk 的局部统计结果
                del counts


    # ==================================================
    # 5. BPE迭代合并（V3: 增量更新）
    # ==================================================

    # --------------------------------------------------
    # 5.1 初始化 pair_counts 和反向索引（只执行一次）
    # --------------------------------------------------

    pair_counts = Counter()
    pair_to_pretokens = {}

    for tokens, freq in pre_token_counts.items():

        # 统计当前 pre-token 中每种相邻 pair 的出现次数
        local_counts = Counter(zip(tokens, tokens[1:]))

        for pair, count in local_counts.items():

            # 更新全局 pair 频率
            pair_counts[pair] += count * freq

            # 建立反向索引：记录包含当前 pair 的 pre-token
            pair_to_pretokens.setdefault(pair, set()).add(tokens)

    # --------------------------------------------------
    # 5.2 BPE 迭代合并
    # --------------------------------------------------

    while len(vocab) < vocab_size: # vocab_size: 最终词表的最大大小

        # 检查是否还存在可以合并的相邻 token 对
        if not pair_counts:
            break

        # --------------------------------------------------
        # 5.2.1 选择最高频token对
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
        # 5.2.2 更新词表和合并规则
        # --------------------------------------------------

        # 拼接两个 bytes 对象，生成新的 token
        new_token = best_pair[0] + best_pair[1]

        # 为新 token 分配 ID，并加入词表
        # 词表大小增加 1，原有 token 保留
        vocab[len(vocab)] = new_token

        # 将本次合并规则追加到列表末尾，保留合并顺序
        merges.append(best_pair) # merges 数据类型：list[tuple[bytes, bytes]]

        # --------------------------------------------------
        # 5.2.3 查找并合并受影响的 pre-token
        # --------------------------------------------------

        # 通过反向索引找到所有包含 best_pair 的序列
        affected_pretokens = list(pair_to_pretokens[best_pair])

        # 暂存本轮合并后的新序列及其频率
        new_pre_token_counts = Counter()

        # 只遍历受到本轮合并影响的 pre-token
        for tokens in affected_pretokens:

            freq = pre_token_counts[tokens]

            # 保存当前序列合并后的结果
            new_tokens = []
            i = 0

            # 从左到右执行 BPE 合并
            while i < len(tokens):
                if (
                    i < len(tokens) - 1
                    and (tokens[i], tokens[i + 1]) == best_pair
                ):
                    # 匹配成功：合并两个 token
                    new_tokens.append(new_token)
                    i += 2
                else:
                    # 匹配失败：保留当前 token
                    new_tokens.append(tokens[i])
                    i += 1

            # ----------------------------------------------
            # 减去旧序列对全局 pair 频率的贡献
            # ----------------------------------------------

            old_local_counts = Counter(zip(tokens, tokens[1:]))

            for pair, count in old_local_counts.items():

                # 减去旧序列贡献的频率
                pair_counts[pair] -= count * freq

                # 删除全局频率为 0 的 pair
                if pair_counts[pair] == 0:
                    del pair_counts[pair]

                # 从反向索引中移除旧序列
                pair_to_pretokens[pair].remove(tokens)

                # 如果没有其他序列包含该 pair，则删除对应索引
                if not pair_to_pretokens[pair]:
                    del pair_to_pretokens[pair]

            # 暂存合并后的序列及其频率
            new_pre_token_counts[tuple(new_tokens)] += freq

            # 从全局 pre_token_counts 中删除旧序列
            pre_token_counts.pop(tokens)

        # --------------------------------------------------
        # 5.2.4 加入新序列及其统计结果
        # --------------------------------------------------

        # 遍历本轮合并产生的新序列及其频率
        for tokens, freq in new_pre_token_counts.items():

            # ----------------------------------------------
            # 4.1 更新 pre_token_counts
            # ----------------------------------------------

            # 将新序列及其频率加入全局 Counter
            # 使用 +=，避免相同的新序列覆盖原有频率
            pre_token_counts[tokens] += freq

            # ----------------------------------------------
            # 4.2 更新 pair_counts
            # ----------------------------------------------

            # 统计新序列中各个相邻 pair 的出现次数
            new_local_counts = Counter(zip(tokens, tokens[1:]))

            for pair, count in new_local_counts.items():

                # 将新序列对全局 pair 频率的贡献加入统计
                pair_counts[pair] += count * freq

                # ------------------------------------------
                # 4.3 更新 pair_to_pretokens
                # ------------------------------------------

                # 建立或更新反向索引，记录包含该 pair 的新序列
                pair_to_pretokens.setdefault(pair, set()).add(tokens)

    # ==================================================
    # 6. 返回词表与合并规则
    # ==================================================

    return vocab, merges


