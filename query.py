#!/usr/bin/env python3
"""
主要改动：
1. Query 文本加 bge query 前缀（asymmetric 用法）
2. 多字段分开检索，用 RRF（Reciprocal Rank Fusion）合并，替代加权平均向量
3. 去重：同一 case_id 只保留最高分的那条
4. 返回同 case 的相邻 chunk，便于上下文补全
"""

import sqlite3, numpy as np, faiss, os
from collections import defaultdict
from sentence_transformers import SentenceTransformer

INDEX_DIR  = "data/faiss"
DB_PATH    = os.path.join(INDEX_DIR, "metadata.db")
INDEX_PATH = os.path.join(INDEX_DIR, "faiss.index")

MODEL_NAME = "BAAI/bge-large-zh-v1.5"

# ✅ 修复1：bge query 前缀（与 index 时的 passage 前缀对应）
BGE_QUERY_PREFIX = "为我生成一个表示以下问题的向量："

# RRF 参数
RRF_K = 60


# ---------- 工具函数 ----------

def encode_query(model, text: str) -> np.ndarray:
    """Query 向量：加 query 前缀 + 归一化"""
    return model.encode(
        BGE_QUERY_PREFIX + text,
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32").reshape(1, -1)


def fetch_meta(conn, faiss_ids: list[int]) -> dict:
    """批量查询 metadata"""
    placeholders = ",".join("?" * len(faiss_ids))
    rows = conn.execute(
        f"SELECT faiss_id, case_id, field, chunk_index, total_chunks, snippet, filename "
        f"FROM metadata WHERE faiss_id IN ({placeholders})",
        faiss_ids
    ).fetchall()
    return {r[0]: r for r in rows}


def fetch_context_chunks(conn, case_id: str, field: str, chunk_index: int, total_chunks: int,
                          window: int = 1) -> str:
    """
    取相邻 chunk 拼接成上下文（前后各 window 个）
    用于最终呈现给用户时补全上下文
    """
    lo = max(0, chunk_index - window)
    hi = min(total_chunks - 1, chunk_index + window)
    placeholders = ",".join("?" * (hi - lo + 1))
    rows = conn.execute(
        f"SELECT chunk_index, snippet FROM metadata "
        f"WHERE case_id=? AND field=? AND chunk_index IN ({placeholders}) "
        f"ORDER BY chunk_index",
        [case_id, field] + list(range(lo, hi + 1))
    ).fetchall()
    return "……".join(r[1] for r in rows)


# ---------- RRF 合并 ----------

def rrf_merge(ranked_lists: list[list[tuple]], k: int = RRF_K) -> list[tuple]:
    """
    ranked_lists: 每个元素是 [(faiss_id, score), ...] 已按 score 降序
    返回 RRF 合并后的 [(faiss_id, rrf_score), ...] 降序
    """
    scores = defaultdict(float)
    for ranked in ranked_lists:
        for rank, (fid, _) in enumerate(ranked):
            scores[fid] += 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# ---------- 主检索函数 ----------

def search(
    appeal_text: str = "",          # 上诉请求
    fact_text: str = "",            # 事实描述（一审查明 / 二审查明）
    judgment_text: str = "",        # 判决结果关键词（可选）
    top_k: int = 5,
    fetch_per_query: int = 20,      # 每路检索取多少条用于 RRF
    expand_context: bool = True,    # 是否拼接相邻 chunk
) -> list[dict]:
    """
    多路检索 + RRF 融合 + 同 case 去重
    """
    model = SentenceTransformer(MODEL_NAME, local_files_only=True)
    index = faiss.read_index(INDEX_PATH)
    conn  = sqlite3.connect(DB_PATH)

    queries = []
    if appeal_text.strip():
        queries.append(("上诉请求", appeal_text))
    if fact_text.strip():
        queries.append(("事实", fact_text))
    if judgment_text.strip():
        queries.append(("判决", judgment_text))

    if not queries:
        raise ValueError("至少提供一个查询文本")

    # 每路 query 分开检索，收集排名列表
    ranked_lists = []
    for name, text in queries:
        qvec = encode_query(model, text)
        D, I = index.search(qvec, fetch_per_query)
        ranked = [(int(fid), float(score)) for fid, score in zip(I[0], D[0]) if fid >= 0]
        ranked_lists.append(ranked)
        print(f"  [{name}] top1 score: {ranked[0][1]:.4f}" if ranked else f"  [{name}] no results")

    # RRF 融合
    merged = rrf_merge(ranked_lists)

    # 批量查询 metadata
    all_fids = [fid for fid, _ in merged[:top_k * 3]]   # 多取一些，去重后再截断
    meta_map = fetch_meta(conn, all_fids)

    # 同一 case_id 去重，保留 RRF 分最高的那条
    seen_cases = set()
    results = []

    for fid, rrf_score in merged:
        if fid not in meta_map:
            continue
        _, case_id, field, chunk_index, total_chunks, snippet, filename = meta_map[fid]

        if case_id in seen_cases:
            continue
        seen_cases.add(case_id)

        # 可选：拼接相邻 chunk 提供更完整的上下文
        context = snippet
        if expand_context and total_chunks and total_chunks > 1:
            context = fetch_context_chunks(conn, case_id, field, chunk_index, total_chunks)

        results.append({
            "rrf_score": round(rrf_score, 6),
            "case_id":   case_id,
            "field":     field,
            "chunk_index": chunk_index,
            "filename":  filename,
            "snippet":   snippet,       # 命中的那个 chunk
            "context":   context,       # 含上下文的扩展文本（用于喂给 LLM）
        })

        if len(results) >= top_k:
            break

    conn.close()
    return results


# ---------- 测试 ----------

if __name__ == "__main__":
    appeal = """请求撤销原审法院判决，并改判林某健无需向蔡某霞支付共计41456.32元的赔偿款项；
同时请求判令一审及二审案件受理费用由蔡某霞、洪某源、洪某豪及某某财产保险花都支公司共同承担。"""

    fact = """2021年7月14日20时20分许，洪某源驾驶粤N2号轻便二轮摩托车，沿陆丰市东海镇北堤路由西向东行驶。
行驶至下街仔牛奶刨冰店门前路段时，其车辆与同方向行驶、由蔡某椎驾驶并搭载蔡某霞的粤N4号轻便二轮摩托车发生碰撞。
此次事故造成蔡某霞受伤，两车不同程度受损。
事故发生后，陆丰市公安局交通警察部门赶赴现场勘查，并出具事故责任认定书：
认定洪某源承担主要责任，蔡某椎承担次要责任，蔡某霞无事故责任。"""

    results = search(appeal_text=appeal, fact_text=fact, top_k=5)

    print("\n===== 检索结果 =====")
    for i, r in enumerate(results):
        print(f"\n[{i+1}] case_id: {r['case_id']}  field: {r['field']}  rrf_score: {r['rrf_score']}")
        print(f"    snippet: {r['snippet'][:150]}...")