"""LLM API调用模块"""

import os
from dotenv import load_dotenv
from openai import OpenAI

# 加载环境变量
load_dotenv()


def get_client() -> OpenAI:
    """获取OpenAI客户端实例"""
    api_key = os.getenv("LLM_API_KEY")
    api_base = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")

    if not api_key:
        raise ValueError("未配置LLM_API_KEY，请在.env文件中设置")

    return OpenAI(api_key=api_key, base_url=api_base)


def get_model() -> str:
    """获取配置的模型名称"""
    return os.getenv("LLM_MODEL", "gpt-3.5-turbo")


def chat_completion(messages: list, temperature: float = 0.7) -> str:
    """
    调用LLM进行对话补全

    Args:
        messages: 消息列表，格式 [{"role": "user", "content": "..."}]
        temperature: 温度参数

    Returns:
        LLM返回的文本内容
    """
    client = get_client()
    model = get_model()

    response = client.chat.completions.create(
        model=model, messages=messages, temperature=temperature
    )

    return response.choices[0].message.content


def test_connection() -> bool:
    """测试LLM连接是否正常"""
    try:
        result = chat_completion(
            [{"role": "user", "content": "请回复'连接成功'四个字"}], temperature=0
        )
        print(f"LLM连接测试成功，返回: {result}")
        return True
    except Exception as e:
        print(f"LLM连接测试失败: {e}")
        return False


if __name__ == "__main__":
    test_connection()
