"""语义记忆：ChromaDB + bge-small-zh-v1.5"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"  # ★ 离线模式


import chromadb
from sentence_transformers import SentenceTransformer
from config.settings import (
    EMBEDDING_CACHE_DIR,
    EMBEDDING_MODEL_NAME,
    CHROMA_PERSIST_DIR,
)


class SemanticMemory:
    def __init__(self):
        # ★ 关键：cache_folder 指定到项目内 models/embedding/
        self.encoder = SentenceTransformer(
            EMBEDDING_MODEL_NAME,
            cache_folder=str(EMBEDDING_CACHE_DIR),  # ← 模型存这里
        )

        # ChromaDB 持久化到 data/chroma/
        CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))
        self.collection = self.client.get_or_create_collection(
            name="agent_memory",
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, text: str, metadata: dict = None):
        """存入一条语义记忆"""
        embedding = self.encoder.encode([text])[0].tolist()
        doc_id = f"mem_{self.collection.count()}"
        self.collection.add(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[text],
            metadatas=[metadata or {}],
        )

    def search(self, query: str, top_k: int = 3) -> list[str]:
        """语义检索：返回最相关的 top_k 条记忆"""
        if self.collection.count() == 0:
            return []
        embedding = self.encoder.encode([query])[0].tolist()
        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, self.collection.count()),
        )
        return results["documents"][0]