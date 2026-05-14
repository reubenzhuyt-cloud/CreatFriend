"""TXT聊天记录读取模块"""

import os
import re
from typing import List


def read_txt_file(file_path: str) -> str:
    """读取TXT文件内容"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def split_by_timestamp(content: str, batch_size: int = 200) -> List[str]:
    """
    按时间戳分割聊天记录为多个批次

    支持的时间戳格式：
    - [2025-07-17 02:49:26]
    - 2025-07-17 02:49:26
    - [2025-07-17]
    - 02:49:26

    Returns:
        分割后的文本列表，每个元素是一个批次
    """
    lines = content.strip().split("\n")

    # 时间戳模式
    timestamp_patterns = [
        r"^\[\d{4}[-/]\d{1,2}[-/]\d{1,2}\s+\d{1,2}:\d{2}(?::\d{2})?\]",  # [2025-07-17 02:49:26]
        r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}\s+\d{1,2}:\d{2}(?::\d{2})?",  # 2025-07-17 02:49:26
        r"^\[\d{4}[-/]\d{1,2}[-/]\d{1,2}\]",  # [2025-07-17]
        r"^\d{1,2}:\d{2}:\d{2}\s",  # 02:49:26 用户名: 内容
    ]

    def is_timestamp_line(line: str) -> bool:
        """判断是否是时间戳行"""
        for pattern in timestamp_patterns:
            if re.match(pattern, line.strip()):
                return True
        return False

    # 按时间戳行分割，保留时间戳行作为每批的开始
    batches = []
    current_batch = []
    line_count = 0

    for line in lines:
        stripped = line.strip()

        # 如果是时间戳行且当前批次已满，开始新批次
        if is_timestamp_line(stripped) and line_count >= batch_size:
            if current_batch:
                batches.append("\n".join(current_batch))
            current_batch = []
            line_count = 0

        current_batch.append(line)

        # 只计算非空行
        if stripped:
            line_count += 1

    # 添加最后一个批次
    if current_batch:
        batches.append("\n".join(current_batch))

    return batches


def get_total_lines(content: str) -> int:
    """获取有效行数（非空行）"""
    return len([line for line in content.strip().split("\n") if line.strip()])
