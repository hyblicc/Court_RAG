#!/usr/bin/env python3
"""
根据抽取好的 fields 做 embedding 并建立 FAISS 索引。
策略示例：
- 对每个 case，创建多条向量：
  1) 上诉请求 embedding
  2) 一审查明事实 embedding
  3) 事实认定 embedding
  4) 判决结果 embedding
FAISS 只保存向量和 id，元数据存 SQLite（case_id, field, snippet, filename）
"""
import os, json, sqlite3
from glob import glob
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

RECORD_DIR = "data/records"
INDEX_DIR = "data/faiss"
os.makedirs(INDEX_DIR, exist_ok=True)
DB_PATH = os.path.join(INDEX_DIR, "metadata.db")
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"  # 可替换成更适合中文的模型

# fields to embed (you can tune)
FIELDS_TO_EMBED = ["上诉请求", "一审查明事实", "事实认定", "判决结果"]


def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS metadata(
        id INTEGER PRIMARY KEY,
        faiss_id INTEGER,
        case_id TEXT,
        field TEXT,
        snippet TEXT,
        filename TEXT
    )""")
    conn.commit()
    return conn


def main():
    model = SentenceTransformer(MODEL_NAME)
    conn = init_db()
    c = conn.cursor()

    # load existing index if exists
    index_path = os.path.join(INDEX_DIR, "faiss.index")
    dim = model.get_sentence_embedding_dimension()
    if os.path.exists(index_path):
        index = faiss.read_index(index_path)
    else:
        # use inner product with normalized vectors -> cosine sim
        index = faiss.IndexFlatIP(dim)

    next_faiss_id = 1
    # query max existing id
    cur = c.execute("SELECT MAX(faiss_id) FROM metadata").fetchone()
    if cur and cur[0]:
        next_faiss_id = cur[0] + 1

    to_add_vecs = []
    to_add_ids = []
    to_add_meta = []

    for path in glob(os.path.join(RECORD_DIR, "*.json")):
        with open(path, "r", encoding="utf-8") as f:
            rec = json.load(f)
        case_id = rec["case_id"]
        filename = rec.get("filename", "")
        for field in FIELDS_TO_EMBED:
            text = rec["fields"].get(field, "")
            if not text or len(text.strip())<10:
                continue
            # create short snippet (first 2000 chars)
            snippet = text.strip()[:2000]
            emb = model.encode(snippet, convert_to_numpy=True)
            # normalize
            norm = np.linalg.norm(emb)
            if norm==0:
                continue
            emb = emb / norm
            to_add_vecs.append(emb.astype('float32'))
            to_add_ids.append(next_faiss_id)
            to_add_meta.append((next_faiss_id, case_id, field, snippet, filename))
            next_faiss_id += 1

    if len(to_add_vecs)==0:
        print("no new vectors")
        return

    vecs = np.stack(to_add_vecs, axis=0)
    index.add(vecs)  # IndexFlatIP supports add
    # persist index
    faiss.write_index(index, index_path)

    # insert metadata
    for (faiss_id, case_id, field, snippet, filename) in to_add_meta:
        c.execute("INSERT INTO metadata(faiss_id, case_id, field, snippet, filename) VALUES (?,?,?,?,?)",
                  (faiss_id, case_id, field, snippet, filename))
    conn.commit()
    conn.close()
    print(f"added {len(to_add_meta)} vectors, saved index to {index_path}")


if __name__ == "__main__":
    main()
