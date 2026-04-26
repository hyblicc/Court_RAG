#!/usr/bin/env python3
"""
示例查询：用户提供 上诉请求（或摘要） 和 一审查明事实（可选），程序把两者合并向量（可加权），检索 FAISS 返回 topK 并带回 metadata。
"""
import sqlite3, numpy as np, faiss, os
from sentence_transformers import SentenceTransformer

INDEX_DIR = "data/faiss"
DB_PATH = os.path.join(INDEX_DIR, "metadata.db")
INDEX_PATH = os.path.join(INDEX_DIR, "faiss.index")
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


def search(appeal_text="", first_instance_text="", top_k=5, weight_appeal=0.6, weight_first=0.4):
    model = SentenceTransformer(MODEL_NAME)
    parts = []
    if appeal_text:
        parts.append(("appeal", appeal_text, weight_appeal))
    if first_instance_text:
        parts.append(("first", first_instance_text, weight_first))
    # Build a weighted embedding by averaging weighted embeddings
    emb_sum = None
    total_w = 0.0
    for name, text, w in parts:
        e = model.encode(text, convert_to_numpy=True)
        if emb_sum is None:
            emb_sum = w * e
        else:
            emb_sum += w * e
        total_w += w
    if emb_sum is None:
        raise ValueError("empty query")
    emb = emb_sum / total_w
    emb = emb / np.linalg.norm(emb)
    index = faiss.read_index(INDEX_PATH)
    D, I = index.search(emb.reshape(1, -1).astype('float32'), top_k)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    results = []
    for score, idx in zip(D[0], I[0]):
        row = c.execute("SELECT case_id, field, snippet, filename FROM metadata WHERE faiss_id=?", (int(idx),)).fetchone()
        if row:
            results.append({
                "score": float(score),
                "case_id": row[0],
                "field": row[1],
                "snippet": row[2],
                "filename": row[3]
            })
    conn.close()
    return results


if __name__ == "__main__":
    # 示例使用
    a = "被上诉人未按照合同约定履行支付义务，要求支付本金及利息"
    f = "一审认定：被告曾与原告签订借款合同，未能按期还款"
    res = search(appeal_text=a, first_instance_text=f, top_k=5)
    for r in res:
        print(r)
