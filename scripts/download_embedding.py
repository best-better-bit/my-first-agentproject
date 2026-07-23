"""预下载 Embedding 模型到项目 models/embedding/ 目录"""
import os
import sys
from pathlib import Path

# 如果 HuggingFace 打不开，取消下面这行的注释：
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 确保项目根目录在 sys.path 中
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import EMBEDDING_CACHE_DIR, EMBEDDING_MODEL_NAME
from sentence_transformers import SentenceTransformer

def main():
    EMBEDDING_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[下载] {EMBEDDING_MODEL_NAME}")
    print(f"[目标] {EMBEDDING_CACHE_DIR}")

    model = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        cache_folder=str(EMBEDDING_CACHE_DIR),
    )

    # 验证
    test = model.encode(["测试向量化"])
    print(f"[OK] 向量维度: {test.shape}")  # 预期: (1, 512)
    print(f"[OK] 模型已保存至: {EMBEDDING_CACHE_DIR}")

if __name__ == "__main__":
    main()