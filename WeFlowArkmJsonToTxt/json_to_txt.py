# -*- coding: utf-8 -*-
import json
import os
from datetime import datetime


def convert_json_to_txt(json_file, output_dir="txt_output", id_map=None):
    os.makedirs(output_dir, exist_ok=True)

    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    chat_name = data.get("meta", {}).get("name", "chat")
    members = {m["platformId"]: m["accountName"] for m in data.get("members", [])}
    messages = data.get("messages", [])

    if id_map:
        members = {k: id_map.get(v, v) for k, v in members.items()}

    output_file = os.path.join(output_dir, f"{chat_name}.txt")

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(f"聊天记录: {chat_name}\n")
        f.write(f"成员: {', '.join(members.values())}\n")
        f.write("=" * 50 + "\n")

        last_date = None
        for msg in messages:
            ts = msg.get("timestamp", 0)
            if ts:
                dt = datetime.fromtimestamp(ts)
                date_str = dt.strftime("%Y-%m-%d")
                time_str = dt.strftime("%H:%M:%S")
                if date_str != last_date:
                    f.write(f"\n[{date_str}]\n\n")
                    last_date = date_str
            else:
                time_str = ""

            sender = msg.get("accountName") or members.get(
                msg.get("sender", ""), "未知"
            )
            if id_map and sender in id_map:
                sender = id_map[sender]
            content = msg.get("content", "")

            msg_type = msg.get("type", 0)
            if msg_type == 7:
                content = "[表情包]"
            elif msg_type == 80:
                content = f"[系统消息] {content}"
            elif msg_type not in (0, 1):
                content = f"[消息类型:{msg_type}] {content}"

            f.write(f"{time_str} {sender}: {content}\n")

    print(f"已生成: {output_file}")


def setup_id_mapping(members):
    print("\n成员列表:")
    for i, (pid, name) in enumerate(members.items(), 1):
        print(f"  {i}. {name} ({pid})")

    choice = input("\n是否要替换昵称? (y/n): ").strip().lower()
    if choice != "y":
        return None

    id_map = {}
    for pid, name in members.items():
        new_name = input(f"为 [{name}] 设置新昵称 (直接回车保持原样): ").strip()
        if new_name:
            id_map[name] = new_name
    return id_map if id_map else None


if __name__ == "__main__":
    json_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(json_dir, "txt_output")

    json_files = [f for f in os.listdir(json_dir) if f.endswith(".json")]
    if not json_files:
        print("未找到JSON文件")
    else:
        id_map = None
        for jf in json_files:
            filepath = os.path.join(json_dir, jf)
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)

            if id_map is None:
                members = {
                    m["platformId"]: m["accountName"] for m in data.get("members", [])
                }
                id_map = setup_id_mapping(members)

            convert_json_to_txt(filepath, output_dir, id_map)

        print(f"\n完成! 共处理 {len(json_files)} 个文件")
