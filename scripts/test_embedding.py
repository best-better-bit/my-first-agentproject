"""测试 Embedding 模型是否正常工作"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"  # ★ 强制离线，不联网检查
os.environ["TRANSFORMERS_OFFLINE"] = "1"  # ★ 禁止 transformers 联网

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import EMBEDDING_CACHE_DIR, EMBEDDING_MODEL_NAME
from sentence_transformers import SentenceTransformer
import numpy as np

def main():
    # ① 加载模型（从项目 models/embedding/ 读取）
    print(f"[加载] {EMBEDDING_MODEL_NAME}")
    print(f"[路径] {EMBEDDING_CACHE_DIR}")
    model = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        cache_folder=str(EMBEDDING_CACHE_DIR),
    )
    print("[OK] 模型加载成功\n")

    # ② 基础测试：编码 + 维度
    test_text = "测试向量化"
    vec = model.encode([test_text])
    print(f"输入: '{test_text}'")
    print(f"向量维度: {vec.shape}")  # 预期: (1, 512)
    print(f"前5个值: {vec[0][:5]}\n")

    # ③ 语义相似度测试（核心功能验证）
    sentences = [
        "桌上有一个红色的杯子",       # 基准句
        "桌子上放着一个红色水杯",     # 意思相近 → 相似度应高
        "今天天气真不错",            # 意思无关 → 相似度应低
        "帮我看看桌上有没有杯子",     # 相关 → 相似度应较高
    ]

    embeddings = model.encode(sentences)

    # 计算与第一句的余弦相似度
    base = embeddings[0]
    print("=== 语义相似度（与'桌上有一个红色的杯子'对比）===")
    for i, s in enumerate(sentences[1:], 1):
        sim = np.dot(base, embeddings[i]) / (
            np.linalg.norm(base) * np.linalg.norm(embeddings[i])
        )
        print(f"  {sim:.4f}  ←  '{s}'")

    # ④ 预期结果
    print("\n=== 预期 ===")
    print("  高 (>0.8)  ← '桌子上放着一个红色水杯'（意思相近）")
    print("  低 (<0.5)  ← '今天天气真不错'（意思无关）")
    print("  中高       ← '帮我看看桌上有没有杯子'（相关）")

if __name__ == "__main__":
    main()