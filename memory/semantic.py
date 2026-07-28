import os
import sys
import io

# === ChromaDB 遥测警告静默（模块级，所有导入方式均生效） ===
class _TelemetryFilter(io.TextIOBase):
    """过滤 ChromaDB posthog 遥测警告，保留其余 stderr 输出"""
    def __init__(self, original):
        self._original = original
    def write(self, s):
        if "Failed to send telemetry event" not in s:
            self._original.write(s)
        return len(s)
    def flush(self):
        self._original.flush()

# 仅在 stderr 尚未被包装时激活（避免重复包装）
if not isinstance(sys.stderr, _TelemetryFilter):
    sys.stderr = _TelemetryFilter(sys.stderr)

# ✅ 环境变量 + 猴子补丁双重保险（保留作为纵深防御）
os.environ["CHROMA_TELEMETRY_ENABLED"] = "false"
os.environ["ANONYMIZED_TELEMETRY"] = "false"

try:
    import posthog
    posthog.Client.capture = lambda self, *a, **kw: None
except ImportError:
    pass
# =================================================================

from sentence_transformers import SentenceTransformer
import chromadb

# === 配置常量（与技术栈清单 v2.0 §3.3 严格对齐） ===
EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
EMBEDDING_CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "embedding")
CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "chroma")


class SemanticMemory:
    """长期语义记忆模块，基于 bge-small-zh-v1.5 + ChromaDB"""

    def __init__(self, collection_name: str = "long_term_memory"):
        # 1. 加载嵌入模型（离线模式下从本地缓存读取）
        self._model = SentenceTransformer(
            EMBEDDING_MODEL_NAME,
            cache_folder=EMBEDDING_CACHE_DIR
        )

        # ✅ 暴露向量维度，供外部模块读取
        self.dim = self._model.get_sentence_embedding_dimension()

        # 2. 初始化 ChromaDB 持久化客户端
        self._client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

        # 3. 获取或创建集合（使用余弦相似度，与 bge 模型匹配）
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def encode(self, texts: list[str]) -> list[list[float]]:
        """将文本列表编码为向量列表"""
        embeddings = self._model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()

    def add(self, ids: list[str], texts: list[str], metadatas: list[dict] | None = None) -> None:
        """向长期记忆中添加文档"""
        embeddings = self.encode(texts)
        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )

    def query(self, query_text: str, n_results: int = 5) -> dict:
        """语义检索，返回最相似的 n_results 条记录"""
        query_embedding = self.encode([query_text])[0]
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )
        return results

    def count(self) -> int:
        """返回当前集合中的文档总数"""
        return self._collection.count()


# === 模块直接运行时的验证入口 ===
if __name__ == "__main__":
    sm = SemanticMemory()
    print(f"✅ SemanticMemory 初始化成功, dim={sm.dim}")
    print(f"   模型: {EMBEDDING_MODEL_NAME}")
    print(f"   缓存: {EMBEDDING_CACHE_DIR}")
    print(f"   ChromaDB: {CHROMA_PERSIST_DIR}")
    print(f"   当前文档数: {sm.count()}")