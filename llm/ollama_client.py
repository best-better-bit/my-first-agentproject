"""
Ollama LLM 客户端
- 封装 /api/chat 接口
- 支持流式 / 非流式
- 从 config.settings 读取默认参数
"""

from __future__ import annotations

import json
from typing import Generator

import requests

from config.settings import (
    OLLAMA_CHAT_ENDPOINT,
    LLM_MODEL_MAIN,
    LLM_MODEL_LIGHT,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
)


# ──────────────────────────────────────────────
# 核心调用
# ──────────────────────────────────────────────

def chat(
    messages: list[dict],
    *,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    stream: bool = False,
    timeout: int = 120,
) -> str | Generator[str, None, None]:
    """
    调用 Ollama /api/chat。

    Parameters
    ----------
    messages : list[dict]
        OpenAI 风格消息列表，如 [{"role": "user", "content": "你好"}]
    model : str, optional
        模型名，默认用 settings 里的 LLM_MODEL_MAIN
    temperature : float, optional
        默认用 settings 里的 LLM_TEMPERATURE
    max_tokens : int, optional
        默认用 settings 里的 LLM_MAX_TOKENS
    stream : bool
        True → 返回生成器，逐 token 产出；False → 返回完整字符串
    timeout : int
        HTTP 超时秒数

    Returns
    -------
    str  (stream=False)
    Generator[str]  (stream=True)
    """
    model = model or LLM_MODEL_MAIN
    temperature = temperature if temperature is not None else LLM_TEMPERATURE
    max_tokens = max_tokens or LLM_MAX_TOKENS

    payload = {
        "model": model,
        "messages": messages,
        "stream": stream,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }

    # ---------- 非流式 ----------
    if not stream:
        try:
            resp = requests.post(
                OLLAMA_CHAT_ENDPOINT,
                json=payload,
                timeout=timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["message"]["content"]
        except requests.ConnectionError:
            raise ConnectionError(
                "❌ 无法连接 Ollama，请确认：\n"
                "   1) ollama serve 正在运行\n"
                "   2) 地址正确：http://localhost:11434"
            )
        except requests.Timeout:
            raise TimeoutError(f"⏱ Ollama 响应超时（{timeout}s），模型可能过大或机器负载高")
        except (KeyError, json.JSONDecodeError) as e:
            raise RuntimeError(f"Ollama 返回格式异常: {e}\n原始响应: {resp.text[:500]}")

    # ---------- 流式 ----------
    def _stream() -> Generator[str, None, None]:
        try:
            with requests.post(
                OLLAMA_CHAT_ENDPOINT,
                json=payload,
                stream=True,
                timeout=timeout,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if chunk.get("done"):
                        break
        except requests.ConnectionError:
            raise ConnectionError("❌ 无法连接 Ollama（流式）")

    return _stream()


# ──────────────────────────────────────────────
# 便捷函数
# ──────────────────────────────────────────────

def ask(
    prompt: str,
    *,
    system: str | None = None,
    model: str | None = None,
    **kwargs,
) -> str:
    """单轮问答快捷方式。"""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return chat(messages, model=model, **kwargs)


def ask_light(prompt: str, **kwargs) -> str:
    """用轻量模型（路由/分类等简单任务）。"""
    return ask(prompt, model=LLM_MODEL_LIGHT, **kwargs)


# ──────────────────────────────────────────────
# 连通性自检
# ──────────────────────────────────────────────

def health_check() -> bool:
    """检查 Ollama 是否在线。"""
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        return r.status_code == 200
    except requests.ConnectionError:
        return False


# ──────────────────────────────────────────────
# 直接运行时做快速测试
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("🔍 检查 Ollama 连接...")
    if not health_check():
        print("❌ Ollama 未运行，请先执行: ollama serve")
        raise SystemExit(1)
    print("✅ Ollama 在线\n")

    print(f"📤 测试模型: {LLM_MODEL_MAIN}")
    print(f"   温度: {LLM_TEMPERATURE}, 最大token: {LLM_MAX_TOKENS}\n")

    answer = ask("用一句话介绍你自己。")
    print(f"🤖 回复: {answer}\n")

    print("📤 测试轻量模型: " + LLM_MODEL_LIGHT)
    answer2 = ask_light("1+1等于几？只回答数字。")
    print(f"🤖 回复: {answer2}\n")

    print("🎉 ollama_client 自检通过！")