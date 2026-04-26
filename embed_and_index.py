#!/usr/bin/env python3
"""
embed_and_index.py  [修复版]
主要改动：
1. 模型换成 BAAI/bge-large-zh-v1.5（中文检索 SOTA）
2. 长章节按句子边界分 chunk（500字），避免整段压缩成一个向量
3. Index 文本加 passage 前缀（bge asymmetric 用法）
4. SQLite 增加 chunk_index 字段，便于 query 时还原上下文
"""

import os, json, sqlite3
from glob import glob
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import re

RECORD_DIR  = "data/records"
INDEX_DIR   = "data/faiss"
os.makedirs(INDEX_DIR, exist_ok=True)
DB_PATH     = os.path.join(INDEX_DIR, "metadata.db")
INDEX_PATH  = os.path.join(INDEX_DIR, "faiss.index")

MODEL_NAME = "BAAI/bge-large-zh-v1.5"

BGE_PASSAGE_PREFIX = "为我生成一个表示以下文档的向量："

FIELDS_TO_EMBED = ["上诉请求", "起诉请求", "一审查明事实", "二审查明事实",
                   "事实认定", "本院认为", "判决结果", "责任划分"]

CHUNK_SIZE = 500   # 每个 chunk 最大字符数
OVERLAP    = 50    # 相邻 chunk 重叠字符数（防止语义截断）


# ---------- 文本分 chunk ----------

def split_by_sentences(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """按中文句子边界做滑动窗口分割"""
    sentences = re.split(r'(?<=[。；！？\n])', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    chunks, current = [], ""
    for sent in sentences:
        if len(current) + len(sent) <= chunk_size:
            current += sent
        else:
            if current:
                chunks.append(current)
            current = (current[-overlap:] if overlap and len(current) > overlap else "") + sent
    if current:
        chunks.append(current)
    return chunks if chunks else [text[:chunk_size]]


# ---------- DB ----------

def init_db(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS metadata(
        id          INTEGER PRIMARY KEY,
        faiss_id    INTEGER UNIQUE,
        case_id     TEXT,
        field       TEXT,
        chunk_index INTEGER,
        total_chunks INTEGER,
        snippet     TEXT,
        filename    TEXT
    )""")
    conn.commit()


def get_next_faiss_id(conn) -> int:
    row = conn.execute("SELECT MAX(faiss_id) FROM metadata").fetchone()
    return (row[0] + 1) if row and row[0] else 1


def already_indexed(conn, case_id: str, field: str) -> bool:
    """避免重复 index 同一 case 的同一字段"""
    row = conn.execute(
        "SELECT 1 FROM metadata WHERE case_id=? AND field=? LIMIT 1",
        (case_id, field)
    ).fetchone()
    return row is not None


# ---------- 主流程 ----------

def main():
    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    dim   = model.get_sentence_embedding_dimension()
    print(f"Embedding dim: {dim}")

    conn = sqlite3.connect(DB_PATH)
    init_db(conn)

    # 加载或新建 FAISS index
    if os.path.exists(INDEX_PATH):
        index = faiss.read_index(INDEX_PATH)
        print(f"Loaded existing index: {index.ntotal} vectors")
    else:
        index = faiss.IndexFlatIP(dim)   # 归一化后 IP == cosine sim
        print("Created new FAISS index")

    next_id = get_next_faiss_id(conn)
    to_add_vecs, to_add_meta = [], []

    record_files = glob(os.path.join(RECORD_DIR, "*.json"))
    print(f"Found {len(record_files)} records")

    for path in record_files:
        with open(path, "r", encoding="utf-8") as f:
            rec = json.load(f)

        case_id  = rec["case_id"]
        filename = rec.get("filename", "")

        for field in FIELDS_TO_EMBED:
            text = rec["fields"].get(field, "").strip()
            if len(text) < 10:
                continue

            if already_indexed(conn, case_id, field):
                continue   # 增量更新：跳过已入库的

            # ✅ 修复2：长文本分 chunk，而不是整段压成一个向量
            chunks = split_by_sentences(text)
            total  = len(chunks)

            for ci, chunk in enumerate(chunks):
                # ✅ 修复3：bge passage 前缀
                encode_text = BGE_PASSAGE_PREFIX + chunk
                emb = model.encode(encode_text, convert_to_numpy=True, normalize_embeddings=True)

                to_add_vecs.append(emb.astype("float32"))
                to_add_meta.append({
                    "faiss_id":     next_id,
                    "case_id":      case_id,
                    "field":        field,
                    "chunk_index":  ci,
                    "total_chunks": total,
                    "snippet":      chunk,
                    "filename":     filename,
                })
                next_id += 1

        print(f"  Processed: {case_id}  ({len(to_add_vecs)} new vectors so far)")

    if not to_add_vecs:
        print("No new vectors to add.")
        conn.close()
        return

    # 批量写入 FAISS
    vecs = np.stack(to_add_vecs)
    index.add(vecs)
    faiss.write_index(index, INDEX_PATH)
    print(f"FAISS index saved: {index.ntotal} total vectors")

    # 批量写入 SQLite
    conn.executemany(
        """INSERT OR IGNORE INTO metadata
           (faiss_id, case_id, field, chunk_index, total_chunks, snippet, filename)
           VALUES (:faiss_id, :case_id, :field, :chunk_index, :total_chunks, :snippet, :filename)""",
        to_add_meta
    )
    conn.commit()
    conn.close()
    print(f"Done: added {len(to_add_meta)} chunks to index.")


if __name__ == "__main__":
    main()