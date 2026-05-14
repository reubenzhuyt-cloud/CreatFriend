"""主入口文件"""

import os
import sys
import io
import argparse

# Windows中文编码修复
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(__file__))

from src.txt_reader import read_txt_file
from src.llm_client import test_connection
from src.analyzer import analyze_chat, save_results


def test_txt_read():
    """测试TXT读取功能"""
    test_file = os.path.join(os.path.dirname(__file__), "input", "sample.txt")

    if not os.path.exists(test_file):
        print(f"[错误] 测试文件不存在: {test_file}")
        print("请在 input/ 目录下放置 sample.txt 文件")
        return False

    try:
        content = read_txt_file(test_file)

        print(f"[成功] 读取文件: {test_file}")
        print(f"[成功] 文件大小: {len(content)} 字符")
        print(f"\n--- 内容预览 ---")
        print(content[:300])

        return True
    except Exception as e:
        print(f"[错误] 读取失败: {e}")
        return False


def test_llm():
    """测试LLM连接"""
    print("\n--- 测试LLM连接 ---")
    return test_connection()


def run_analysis(input_file: str = None):
    """运行完整分析"""
    if input_file is None:
        input_file = os.path.join(os.path.dirname(__file__), "input", "sample.txt")

    # 检查文件是否存在
    if not os.path.exists(input_file):
        print(f"\n[错误] 文件不存在: {input_file}")
        print("请检查文件路径是否正确")
        return

    output_dir = os.path.join(os.path.dirname(__file__), "output")

    print("\n" + "~" * 50)
    print("  欢迎使用聊天记录性格分析工具")
    print("  让AI帮你读懂聊天中的性格密码")
    print("~" * 50)

    try:
        results = analyze_chat(input_file, output_dir)
        saved_files = save_results(results, output_dir)

        print("\n" + "~" * 50)
        print("  所有工作已完成!")
        print("~" * 50)
        print(f"\n  生成了 {len(saved_files)} 份分析报告:")
        for f in saved_files:
            print(f"    - {os.path.basename(f)}")
        print(f"\n  报告保存在: {output_dir}")
        print("\n  提示: 打开报告文件可查看详细的分析结果")

    except Exception as e:
        print(f"\n[错误] 分析过程中出现问题: {e}")
        print("请检查输入文件格式是否正确")


def interactive_menu():
    """交互式菜单"""
    while True:
        print()
        print("=" * 40)
        print("  聊天记录性格分析工具")
        print("=" * 40)
        print()
        print("1. 运行基础测试")
        print("2. 分析默认文件 (input/sample.txt)")
        print("3. 分析指定文件")
        print("4. 退出")
        print()

        choice = input("请选择操作 [1-4]: ").strip()

        if choice == "1":
            print()
            print("=" * 50)
            print("基础功能测试")
            print("=" * 50)
            txt_ok = test_txt_read()
            llm_ok = test_llm()
            print("\n--- 测试结果汇总 ---")
            print(f"TXT读取: {'通过' if txt_ok else '失败'}")
            print(f"LLM连接: {'通过' if llm_ok else '失败'}")

        elif choice == "2":
            run_analysis()

        elif choice == "3":
            filepath = input("请输入文件路径: ").strip()
            if filepath:
                run_analysis(filepath)
            else:
                print("路径不能为空")

        elif choice == "4":
            print("再见！")
            break

        else:
            print("无效选择，请重试")


def main():
    parser = argparse.ArgumentParser(description="聊天记录性格分析工具")
    parser.add_argument("--test", action="store_true", help="运行基础测试")
    parser.add_argument("--input", "-i", type=str, help="输入文件路径")
    parser.add_argument("--analyze", action="store_true", help="运行完整分析")

    args = parser.parse_args()

    if args.test:
        print("=" * 50)
        print("基础功能测试")
        print("=" * 50)
        txt_ok = test_txt_read()
        llm_ok = test_llm()

        print("\n--- 测试结果汇总 ---")
        print(f"TXT读取: {'通过' if txt_ok else '失败'}")
        print(f"LLM连接: {'通过' if llm_ok else '失败'}")
        return

    if args.analyze or args.input:
        run_analysis(args.input)
        return

    # 无参数时显示交互式菜单
    interactive_menu()


if __name__ == "__main__":
    main()
