import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


# === 配置常量（与技术栈清单 v2.0 §3.4 对齐） ===
DEFAULT_CAPACITY = 20          # 最大保留对话轮数
DECAY_HALF_LIFE = 300.0        # 时间衰减半衰期（秒），5分钟


@dataclass
class ShortTermItem:
    """短期记忆条目"""
    role: str                  # "user" | "assistant" | "system"
    content: str
    timestamp: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)

    @property
    def age(self) -> float:
        """距创建时间的秒数"""
        return time.time() - self.timestamp

    def relevance_score(self, half_life: float = DECAY_HALF_LIFE) -> float:
        """基于时间衰减的相关性分数 (0.0 ~ 1.0)"""
        if half_life <= 0:
            return 1.0
        return 2.0 ** (-self.age / half_life)


class ShortTermMemory:
    """
    短期工作记忆
    - 固定容量 FIFO 队列
    - 支持时间衰减相关性评分
    - 纯内存，无持久化
    """

    def __init__(self, capacity: int = DEFAULT_CAPACITY):
        self.capacity = capacity
        self._buffer: deque[ShortTermItem] = deque(maxlen=capacity)

    def add(self, role: str, content: str, metadata: Optional[dict] = None) -> None:
        """添加一条对话记录（自动淘汰最旧条目）"""
        item = ShortTermItem(
            role=role,
            content=content,
            metadata=metadata or {}
        )
        self._buffer.append(item)

    def get_recent(self, n: Optional[int] = None) -> list[ShortTermItem]:
        """获取最近 n 条记录（默认全部），按时间正序"""
        items = list(self._buffer)
        if n is not None:
            items = items[-n:]
        return items

    def get_context_window(self, max_tokens: int = 2048, tokenizer=None) -> list[ShortTermItem]:
        """
        获取适配 LLM 上下文窗口的记忆片段
        从最新向前选取，直到累计 token 接近上限
        """
        if tokenizer is None:
            # 无 tokenizer 时退化为按条数截取（粗略估算）
            estimated_chars_per_token = 2  # 中文约 1.5~2 字符/token
            max_chars = max_tokens * estimated_chars_per_token
            selected = []
            total_chars = 0
            for item in reversed(self._buffer):
                item_len = len(item.content)
                if total_chars + item_len > max_chars:
                    break
                selected.append(item)
                total_chars += item_len
            return list(reversed(selected))

        # 有 tokenizer 时精确计算
        selected = []
        total_tokens = 0
        for item in reversed(self._buffer):
            tokens = len(tokenizer.encode(item.content))
            if total_tokens + tokens > max_tokens:
                break
            selected.append(item)
            total_tokens += tokens
        return list(reversed(selected))

    def get_weighted_summary(self, top_k: int = 5) -> list[tuple[ShortTermItem, float]]:
        """获取按时间衰减加权排序的 top_k 条记忆"""
        scored = [(item, item.relevance_score()) for item in self._buffer]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def clear(self) -> None:
        """清空短期记忆"""
        self._buffer.clear()

    def __len__(self) -> int:
        return len(self._buffer)

    def __repr__(self) -> str:
        return f"ShortTermMemory(capacity={self.capacity}, current={len(self)})"


# === 模块直接运行时的验证入口 ===
if __name__ == "__main__":
    stm = ShortTermMemory(capacity=5)

    # 模拟对话
    stm.add("user", "你好，请介绍一下自己")
    stm.add("assistant", "我是一个本地离线多模态智能代理。")
    stm.add("user", "你能做什么？")
    stm.add("assistant", "我可以进行语义检索、对话管理和工具调用。")
    stm.add("user", "帮我查一下天气")

    print(f"✅ ShortTermMemory 初始化成功")
    print(f"   {stm}")
    print(f"   当前条目数: {len(stm)}")
    print(f"   容量: {stm.capacity}")
    print()

    print("📋 最近 3 条记录:")
    for item in stm.get_recent(3):
        print(f"   [{item.role}] {item.content[:40]}... (age={item.age:.1f}s)")
    print()

    print("⚖️  时间衰减加权 Top-3:")
    for item, score in stm.get_weighted_summary(3):
        print(f"   score={score:.3f} [{item.role}] {item.content[:30]}...")