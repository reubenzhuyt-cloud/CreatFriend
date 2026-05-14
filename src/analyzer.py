"""聊天记录分析模块"""

import os
import sys
import json
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from .txt_reader import read_txt_file, split_by_timestamp, get_total_lines
from .llm_client import chat_completion


# 每批处理的对话行数
BATCH_SIZE = 200
# 预估每次LLM调用的平均耗时（秒）
ESTIMATED_LLM_CALL_SECONDS = 25


def format_duration(seconds: float) -> str:
    """格式化时长显示"""
    if seconds < 60:
        return f"{seconds:.0f}秒"
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes}分{secs}秒"


def build_first_prompt(batch_content: str) -> str:
    """构建第一批的分析提示词"""
    return f"""请分析以下聊天记录中的两位参与者，输出固定JSON格式。

聊天记录（第1批）：
---
{batch_content}
---

请严格按照以下JSON格式输出，不要输出其他内容：

{{
  "relationship": "两人关系的简短描述",
  "1": {{
    "name": "参与者1的名称/昵称",
    "personality": "性格特征描述",
    "chat_style": "聊天风格描述",
    "habits": ["高频口癖1", "高频口癖2", "高频口癖3"],
    "emotion": "情绪表达方式",
    "communication": "沟通习惯",
    "memory": ["记忆点1", "记忆点2"],
    "example_sentences": ["例句1", "例句2", "例句3"]
  }},
  "2": {{
    "name": "参与者2的名称/昵称",
    "personality": "性格特征描述",
    "chat_style": "聊天风格描述",
    "habits": ["高频口癖1", "高频口癖2", "高频口癖3"],
    "emotion": "情绪表达方式",
    "communication": "沟通习惯",
    "memory": ["记忆点1", "记忆点2"],
    "example_sentences": ["例句1", "例句2", "例句3"]
  }}
}}

关系分析要求：
- 简短描述两人的关系（如：朋友、同事、情侣、上下级等）
- 描述关系的亲疏程度和互动模式
- 一句话概括即可

口癖分析要求：
- 只列出最常出现的3个口癖（按出现频率从高到低排序）
- 口癖必须是真正高频出现的表达，偶尔说一次的不算
- 如果某人没有明显的高频口癖，可以少于3个
- 口癖尽量简短，2-4个字为佳

记忆点要求：
- 记录对话中出现的关键事件、约定、承诺、个人信息等
- 例如：提到的名字、地点、计划、爱好、工作等
- 记忆点要简洁，一句话概括
- 这些记忆将用于后续批次的累积，不能删除

例句要求：
- 只挑选1-2句最能代表该用户说话风格的原话
- 例句必须是真正有代表性的，能体现独特性格或语气
- 普通对话（如"好的"、"嗯"）不算例句
- 保留原文，不要修改
- 例句将用于后续批次的累积，不能删除"""


def build_update_prompt(
    previous_result: str, batch_content: str, batch_num: int, total_batches: int
) -> str:
    """构建后续批次的更新提示词"""
    return f"""基于之前的分析结果和新的聊天记录，请更新分析。

之前的分析结果：
---
{previous_result}
---

新的聊天记录（第{batch_num}/{total_batches}批）：
---
{batch_content}
---

请根据新对话内容，更新并完善分析结果。保持相同的JSON格式输出：

{{
  "relationship": "更新后的关系描述",
  "1": {{
    "name": "参与者1的名称/昵称",
    "personality": "更新后的性格特征",
    "chat_style": "更新后的聊天风格",
    "habits": ["高频口癖1", "高频口癖2", "高频口癖3"],
    "emotion": "更新后的情绪表达",
    "communication": "更新后的沟通习惯",
    "memory": ["原有记忆点...", "新增记忆点"],
    "example_sentences": ["原有例句...", "新增例句"]
  }},
  "2": {{
    "name": "参与者2的名称/昵称",
    "personality": "更新后的性格特征",
    "chat_style": "更新后的聊天风格",
    "habits": ["高频口癖1", "高频口癖2", "高频口癖3"],
    "emotion": "更新后的情绪表达",
    "communication": "更新后的沟通习惯",
    "memory": ["原有记忆点...", "新增记忆点"],
    "example_sentences": ["原有例句...", "新增例句"]
  }}
}}

关系更新规则：
- 根据新对话补充或修正关系描述
- 如果发现新的关系线索，更新描述
- 保持简短，一句话概括

重要更新原则：
- **保留原有内容**：之前的分析结果中有效的信息必须保留
- **增量补充**：在原有基础上添加新发现的特征，不要删除旧内容
- **修正而非覆写**：只有发现明显错误时才修正，用补充说明的方式处理
- **性格扩展**：如果新对话展现了新的一面，在原有描述后补充，不要重写

口癖更新规则（重要）：
- **只保留高频口癖**：最多保留3个最常说的口癖
- **按频率排序**：第一个是最常说的，依次递减
- **低频口癖删除**：如果某个口癖在新对话中很少出现，就删除它
- **新口癖替换**：如果发现更高频的新口癖，替换掉低频的旧口癖
- **口癖要精简**：2-4个字为佳，不要太长

记忆更新规则（极其重要）：
- **只增不减**：之前的记忆必须全部保留，一个都不能删除
- **只能添加**：从新对话中发现新的记忆点，添加到列表末尾
- **每批必须更多**：第N批的记忆数量必须 >= 第N-1批的记忆数量
- **发现新记忆就添加**：名字、地点、事件、计划、爱好、工作等
- **记忆要简洁**：一句话概括一个记忆点

例句更新规则（重要）：
- **精简原则**：总共最多保留3句最有代表性的例句
- **只增不减**：之前的例句必须全部保留，一句都不能删
- **只能添加**：从新对话中挑选新的典型例句，添加到列表末尾
- **挑选标准**：只选真正有代表性的，能体现独特性格或语气的原话
- **排除普通对话**：好的、嗯、可以、知道了等不算例句
- **保留原文**：例句必须是用户原话，不要修改"""


def parse_llm_response(response: str) -> Dict[str, Dict]:
    """解析LLM返回的JSON格式"""
    try:
        # 尝试直接解析
        return json.loads(response)
    except json.JSONDecodeError:
        # 尝试提取JSON部分
        import re

        json_match = re.search(r"\{[\s\S]*\}", response)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass

    # 解析失败，返回原始文本作为包装
    return {"1": {"name": "用户1", "raw": response}, "2": {"name": "用户2", "raw": ""}}


def is_valid_response(parsed: Dict, response: str) -> bool:
    """检测响应是否有效（非错误信息）"""
    # 检测错误关键词
    error_keywords = [
        "rejected",
        "high risk",
        "error",
        "failed",
        "拒绝",
        "风险",
        "错误",
        "sorry",
        "抱歉",
        "无法",
        "cannot",
        "unable",
    ]

    response_lower = response.lower()
    for keyword in error_keywords:
        if keyword in response_lower:
            return False

    # 检查是否有有效的用户数据
    if "1" not in parsed or "2" not in parsed:
        return False

    # 检查是否有raw字段（说明解析失败）
    if "raw" in parsed.get("1", {}):
        return False

    # 检查是否有name字段
    if "name" not in parsed.get("1", {}):
        return False

    return True


def analyze_chat(file_path: str, output_dir: str = "output") -> Dict[str, str]:
    """
    分析聊天记录，生成双方特征文档

    Returns:
        {"用户1名称": "分析结果", "用户2名称": "分析结果"}
    """
    total_start = time.time()

    # 文件读取阶段
    print("\n" + "=" * 50)
    print("  开始分析聊天记录")
    print("=" * 50)

    print("\n[1/4] 读取文件...")
    read_start = time.time()
    content = read_txt_file(file_path)
    read_time = time.time() - read_start
    total_lines = get_total_lines(content)
    print(f"  文件大小: {len(content)} 字符")
    print(f"  有效行数: {total_lines} 行")
    print(f"  读取耗时: {format_duration(read_time)}")

    # 分割批次
    print(f"\n[2/4] 分割对话批次（每批{BATCH_SIZE}行）...")
    batches = split_by_timestamp(content, BATCH_SIZE)
    total_batches = len(batches)
    print(f"  共分为 {total_batches} 批")

    # 时间预估
    estimated_total = ESTIMATED_LLM_CALL_SECONDS * total_batches
    print(f"\n[3/4] 准备AI分析...")
    print(f"  预估耗时: 约 {format_duration(estimated_total)}")
    print(
        f"  预计完成: {(datetime.now() + timedelta(seconds=estimated_total)).strftime('%H:%M:%S')}"
    )

    # 分析阶段
    print(f"\n[4/4] AI分析中...")
    analysis_start = time.time()
    call_times = []

    current_result = None
    last_valid_result = None  # 保存上一个有效结果
    last_valid_batch = 0  # 上一个有效批次编号

    for i, batch in enumerate(batches, 1):
        batch_start = time.time()

        # 显示状态
        print(f"\n  [{i}/{total_batches}] ━━━━━━━━━━━━━━━━━━━━━━━━━━")
        print(f"    本批内容: {len(batch)} 字符")

        if i == 1:
            # 第一批：初始分析
            prompt = build_first_prompt(batch)
            print(f"    模式: 初始分析")
        else:
            # 后续批次：增量更新
            prompt = build_update_prompt(current_result, batch, i, total_batches)
            print(f"    模式: 增量更新（基于前{i - 1}批结果）")

        print(f"    请求大小: {len(prompt)} 字符")
        print(f"    状态: 正在调用API...")
        sys.stdout.flush()

        try:
            response = chat_completion(
                [
                    {
                        "role": "system",
                        "content": "你是一个专业的性格分析师。请严格按照要求的JSON格式输出，不要输出其他内容。",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.5,
            )

            print(f"    状态: 收到响应，正在验证...")
            sys.stdout.flush()

            # 解析结果
            parsed = parse_llm_response(response)

            # 检查响应是否有效
            if not is_valid_response(parsed, response):
                print(f"    状态: ✗ 响应无效（可能是API拒绝）")
                print(f"    处理: 回退到批次 {last_valid_batch} 的结果")
                if last_valid_result:
                    current_result = last_valid_result
                continue

            # 响应有效，更新当前结果
            current_result = json.dumps(parsed, ensure_ascii=False, indent=2)
            last_valid_result = current_result  # 保存有效结果
            last_valid_batch = i

            batch_time = time.time() - batch_start
            call_times.append(batch_time)

            # 计算进度和预估剩余时间
            avg_time = sum(call_times) / len(call_times)
            remaining = avg_time * (total_batches - i)

            print(f"    状态: 完成 ✓")
            print(f"    耗时: {format_duration(batch_time)}")

            # 输出当前结果并保存
            print(f"\n    当前分析结果：")
            print(f"    ┌─────────────────────────────────────")
            relationship = parsed.get("relationship", "暂无")
            print(f"    │ 关系: {relationship[:50]}...")
            print(f"    │ ───────────────────────────────────")
            for key in ["1", "2"]:
                if key in parsed:
                    user_data = parsed[key]
                    name = user_data.get("name", f"用户{key}")
                    print(f"    │ {name}:")
                    print(
                        f"    │   性格: {user_data.get('personality', '暂无')[:50]}..."
                    )
                    habits = user_data.get("habits", [])
                    if habits:
                        print(f"    │   口癖: {', '.join(habits[:3])}")
                    memory = user_data.get("memory", [])
                    print(f"    │   记忆: {len(memory)}条")
                    example_sentences = user_data.get("example_sentences", [])
                    print(f"    │   例句: {len(example_sentences)}句")
            print(f"    └─────────────────────────────────────")

            # 保存中间结果
            save_intermediate_results(parsed, output_dir, i)

        except Exception as e:
            batch_time = time.time() - batch_start
            print(f"    状态: ✗ 失败")
            print(f"    错误: {str(e)[:100]}")
            print(f"    处理: 跳过本批次，使用上次结果继续")
            # 不更新current_result，使用上次的结果继续

        if i < total_batches:
            if call_times:
                avg_time = sum(call_times) / len(call_times)
                remaining = avg_time * (total_batches - i)
                print(f"    预估剩余: {format_duration(remaining)}")

    # 解析最终结果
    final_parsed = parse_llm_response(current_result)

    # 完成统计
    total_time = time.time() - total_start
    print("\n" + "=" * 50)
    print("  分析完成!")
    print("=" * 50)
    print(f"\n  总耗时: {format_duration(total_time)}")
    print(f"  文件读取: {format_duration(read_time)}")
    print(f"  AI分析: {format_duration(sum(call_times))}")
    print(f"  平均每批: {format_duration(sum(call_times) / len(call_times))}")

    # 转换为输出格式
    results = {}
    relationship = final_parsed.get("relationship", "暂无")
    results["_relationship"] = relationship

    for key in ["1", "2"]:
        if key in final_parsed:
            user_data = final_parsed[key]
            name = user_data.get("name", f"用户{key}")

            # 格式化输出
            formatted = format_user_analysis(user_data)
            results[name] = formatted

    return results


def format_user_analysis(data: Dict) -> str:
    """格式化单个用户的分析结果为markdown"""
    name = data.get("name", "未知")

    # 如果是原始文本，直接返回
    if "raw" in data:
        return data["raw"]

    lines = []
    lines.append(f"## 性格特征\n{data.get('personality', '暂无')}\n")
    lines.append(f"## 聊天风格\n{data.get('chat_style', '暂无')}\n")

    habits = data.get("habits", [])
    if habits:
        lines.append("## 常用口头禅/口癖")
        for h in habits:
            lines.append(f"- {h}")
        lines.append("")

    lines.append(f"## 情绪表达方式\n{data.get('emotion', '暂无')}\n")
    lines.append(f"## 沟通习惯\n{data.get('communication', '暂无')}\n")

    memory = data.get("memory", [])
    if memory:
        lines.append("## 记忆点")
        for m in memory:
            lines.append(f"- {m}")
        lines.append("")

    example_sentences = data.get("example_sentences", [])
    if example_sentences:
        lines.append("## 典型例句")
        for s in example_sentences:
            lines.append(f"> {s}")
        lines.append("")

    return "\n".join(lines)


def save_results(results: Dict[str, str], output_dir: str) -> List[str]:
    """保存分析结果到文件（每人一个文件 + 关系分析）"""
    print("\n正在保存最终分析报告...")

    os.makedirs(output_dir, exist_ok=True)

    saved_files = []

    # 保存关系分析
    relationship = results.get("_relationship", "暂无")
    rel_path = os.path.join(output_dir, "关系分析.md")
    with open(rel_path, "w", encoding="utf-8") as f:
        f.write(f"# 关系分析\n\n")
        f.write(f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("---\n\n")
        f.write(f"{relationship}\n")
    saved_files.append(rel_path)
    print(f"  [1/{len(results)}] 已保存: 关系分析.md")

    # 保存个人分析
    idx = 2
    for name, analysis in results.items():
        if name == "_relationship":
            continue
        # 清理文件名中的特殊字符
        safe_name = "".join(c for c in name if c.isalnum() or c in "_ -")
        file_path = os.path.join(output_dir, f"{safe_name}_分析报告.md")

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(f"# {name} - 聊天特征分析报告\n\n")
            f.write(f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write("---\n\n")
            f.write(analysis)

        saved_files.append(file_path)
        print(f"  [{idx}/{len(results)}] 已保存: {os.path.basename(file_path)}")
        idx += 1

    return saved_files


def save_intermediate_results(parsed: Dict, output_dir: str, batch_num: int):
    """保存中间结果（每批保存到单独文件夹）"""
    # 创建batches文件夹
    batches_dir = os.path.join(output_dir, "batches")
    os.makedirs(batches_dir, exist_ok=True)

    # 为当前batch创建文件夹
    batch_dir = os.path.join(batches_dir, f"batch_{batch_num}")
    os.makedirs(batch_dir, exist_ok=True)

    # 保存关系分析
    relationship = parsed.get("relationship", "暂无")
    rel_path = os.path.join(batch_dir, "关系分析.md")
    with open(rel_path, "w", encoding="utf-8") as f:
        f.write(f"# 关系分析\n\n")
        f.write(f"> 批次: {batch_num}\n")
        f.write(f"> 更新时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("---\n\n")
        f.write(f"{relationship}\n")

    for key in ["1", "2"]:
        if key in parsed:
            user_data = parsed[key]
            name = user_data.get("name", f"用户{key}")
            formatted = format_user_analysis(user_data)

            safe_name = "".join(c for c in name if c.isalnum() or c in "_ -")
            file_path = os.path.join(batch_dir, f"{safe_name}_分析.md")

            with open(file_path, "w", encoding="utf-8") as f:
                f.write(f"# {name} - 聊天特征分析\n\n")
                f.write(f"> 批次: {batch_num}\n")
                f.write(
                    f"> 更新时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                )
                f.write("---\n\n")
                f.write(formatted)
