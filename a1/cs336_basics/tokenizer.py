import pickle
import regex as re
from typing import Iterable, Iterator

from cs336_basics.train_bpe import PAT


class Tokenizer:

    # ==================================================
    # 1. 初始化 Tokenizer
    # ==================================================

    def __init__(
            self,
            vocab: dict[int, bytes],
            merges: list[tuple[bytes, bytes]],
            special_tokens: list[str] | None = None
    ):
        # 保存原始词表和合并规则
        self.vocab = vocab.copy()
        self.merges = merges.copy()

        # 初始化特殊 Token 列表
        self.special_tokens = (
            special_tokens.copy()
            if special_tokens is not None
            else []
        )

        # 构建反向词表：bytes -> ID
        self.token_to_id = {
            token: idx
            for idx, token in self.vocab.items()
        }

        # 为尚未存在于词表中的特殊 Token 分配 ID
        next_id = max(self.vocab, default=-1) + 1

        for token in self.special_tokens:
            token_bytes = token.encode("utf-8")

            if token_bytes not in self.token_to_id:
                self.vocab[next_id] = token_bytes
                self.token_to_id[token_bytes] = next_id

                next_id += 1

        # 构建 BPE 合并优先级字典
        self.merge_ranks = {
            pair: rank
            for rank, pair in enumerate(self.merges)
        }

    # ==================================================
    # 2. 从序列化文件加载 Tokenizer
    # ==================================================

    @classmethod
    def from_files(
            cls,
            vocab_filepath: str,
            merges_filepath: str,
            special_tokens: list[str] | None = None
    ):
        # 加载词表
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)

        # 加载合并规则
        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)

        # 创建并返回 Tokenizer 对象
        return cls(vocab, merges, special_tokens)

    # ==================================================
    # 3. 文本编码（Encoding）
    # ==================================================

    # --------------------------------------------------
    # 3.1 对单个 pre-token 执行 BPE 合并
    # --------------------------------------------------

    def _merge_pretoken(self, pre_token: str) -> list[bytes]:

        # 将 pre-token 拆分为独立的 UTF-8 字节 Token
        byte_sequence = pre_token.encode("utf-8")
        tokens = [bytes([b]) for b in byte_sequence]

        while len(tokens) > 1:

            # 获取所有相邻 pair
            pairs = zip(tokens, tokens[1:])

            # 筛选存在于 BPE 合并规则中的 pair
            valid_pairs = [
                pair
                for pair in pairs
                if pair in self.merge_ranks
            ]

            # 不存在可用合并规则时结束合并
            if not valid_pairs:
                break

            # 选择 rank 最小、合并优先级最高的 pair
            best_pair = min(
                valid_pairs,
                key=lambda pair: self.merge_ranks[pair]
            )

            # 拼接两个 Token，生成合并后的 Token
            new_token = best_pair[0] + best_pair[1]

            # 从左到右合并所有匹配 best_pair 的位置
            new_tokens = []
            i = 0

            while i < len(tokens):

                if (
                    i < len(tokens) - 1
                    and (tokens[i], tokens[i + 1]) == best_pair
                ):
                    new_tokens.append(new_token)
                    i += 2

                else:
                    new_tokens.append(tokens[i])
                    i += 1

            # 更新 Token 序列，进入下一轮合并
            tokens = new_tokens

        return tokens

    # --------------------------------------------------
    # 3.2 对普通文本进行编码
    # --------------------------------------------------

    def _encode_text(self, text: str) -> list[int]:

        token_ids = []

        # 使用 GPT-2 正则表达式进行预分词
        for match in re.finditer(PAT, text):

            pre_token = match.group()

            # 对单个 pre-token 应用 BPE 合并规则
            tokens = self._merge_pretoken(pre_token)

            # 通过反向词表将 Token 转换为 ID
            token_ids.extend(
                self.token_to_id[token]
                for token in tokens
            )

        return token_ids

    # --------------------------------------------------
    # 3.3 处理特殊 Token 并完成文本编码
    # --------------------------------------------------

    def encode(self, text: str) -> list[int]:

        # 没有特殊 Token 时，直接编码普通文本
        if not self.special_tokens:
            return self._encode_text(text)

        # 按长度降序排列，优先匹配较长的特殊 Token
        special_tokens = sorted(
            self.special_tokens,
            key=len,
            reverse=True
        )

        # 构建带捕获组的特殊 Token 匹配表达式
        pattern = "(" + "|".join(
            re.escape(token)
            for token in special_tokens
        ) + ")"

        # 切分文本，同时保留特殊 Token
        parts = re.split(pattern, text)

        token_ids = []

        for part in parts:

            # 跳过空字符串
            if not part:
                continue

            # 特殊 Token 直接映射为 ID
            if part in self.special_tokens:
                token_bytes = part.encode("utf-8")

                token_ids.append(
                    self.token_to_id[token_bytes]
                )

            # 普通文本执行预分词和 BPE 合并
            else:
                token_ids.extend(
                    self._encode_text(part)
                )

        return token_ids

    # ==================================================
    # 4. 文本解码（Decoding）
    # ==================================================

    def decode(self, ids: list[int]) -> str:

        # 根据 Token ID 查找对应的字节序列并拼接
        byte_sequence = b"".join(
            self.vocab[idx]
            for idx in ids
        )

        # 统一执行 UTF-8 解码
        return byte_sequence.decode(
            "utf-8", errors="replace"
        )

    # ==================================================
    # 5. 流式编码（Streaming Encoding）
    # ==================================================

    def encode_iterable(
            self,
            iterable: Iterable[str]
    ) -> Iterator[int]:

        # 保存尚未确定安全编码边界的文本
        buffer = ""

        # 初始化特殊 Token 匹配规则
        if self.special_tokens:
            special_tokens = sorted(
                self.special_tokens,
                key=len,
                reverse=True
            )

            special_pattern = re.compile(
                "|".join(re.escape(token) for token in special_tokens)
            )

            reserve = max(map(len, special_tokens)) - 1

        else:
            special_pattern = None
            reserve = 0

        for chunk in iterable:

            buffer += chunk

            # 查找当前缓冲区中的 pre-token
            matches = list(re.finditer(PAT, buffer))

            # 保留最后两个 pre-token，避免切分边界影响预分词
            if len(matches) > 2:

                safe_end = matches[-2].start()

                # 为可能尚未接收完整的特殊 Token 保留空间
                if special_pattern is not None:

                    safe_end = min(
                        safe_end,
                        max(0, len(buffer) - reserve)
                    )

                    # 确保 safe_end 不落在 pre-token 内部
                    for match in matches:
                        if match.start() < safe_end < match.end():
                            safe_end = match.start()
                            break

                    # 避免在完整的特殊 Token 中间切分
                    for match in special_pattern.finditer(buffer):
                        if match.start() < safe_end < match.end():
                            safe_end = match.start()
                            break

                # 编码安全边界之前的文本
                if safe_end > 0:
                    yield from self.encode(buffer[:safe_end])
                    buffer = buffer[safe_end:]

        # 输入结束后，处理剩余文本
        if buffer:
            yield from self.encode(buffer)