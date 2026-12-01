import os
from typing import BinaryIO


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    将文件划分为多个可以独立统计的文本块（Chunk）。
    如果找到的分块边界发生重叠，最终返回的分块数量可能少于期望数量。
    """
    assert isinstance(split_special_token, bytes), "特殊 Token 必须使用字节串（bytes）表示"

    # 获取文件的总字节数
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # 初步确定各个分块边界的位置，使分块在文件中均匀分布
    # 每个分块从前一个边界位置开始，但不包含最后一个边界位置
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # 每次向后读取 4 KB（4096 字节）的数据

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # 将文件读取位置移动到初步确定的边界位置

        while True:
            mini_chunk = file.read(mini_chunk_size)  # 读取一个小数据块

            # 如果到达文件末尾，则将当前分块边界设置为文件末尾
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # 在当前读取的小数据块中查找特殊 Token
            found_at = mini_chunk.find(split_special_token)

            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break

            initial_position += mini_chunk_size

    # 确保所有分块边界位置唯一，但最终分块数量可能少于期望数量
    return sorted(set(chunk_boundaries))