#!/usr/bin/env python3
"""
extract_fields.py  [5段切片版]
目标字段（按文书顺序）：
  1. 上诉请求
  2. 原审查明事实
  3. 二审查明事实
  4. 本院认为
  5. 判决结果

切片策略：
  - 先在全文中定位每个字段的"起始锚点"位置
  - 按位置排序后，用"下一个字段的起始位置"作为当前字段的结束位置
  - 这样天然避免跨段混入，且不依赖硬编码的结束词

LLM 兜底：规则抽取失败的字段交给 DeepSeek 补充
"""

import re, os, json
from glob import glob
from dataclasses import dataclass
from openai import OpenAI
from env_utils import DEEPSEEK_API_KEY,DEEPSEEK_BASEURL
RAW_DIR = "data/raw_json"
OUT_DIR = "data/records"
os.makedirs(OUT_DIR, exist_ok=True)

# ===================== 锚点配置 =====================
# 每个字段：多个候选起始锚点（按优先级排列，取第一个命中的）
# 注意：同一文书里 "查明" 可能出现多次，所以原审/二审要用更具体的词优先

FIELD_ANCHORS: dict[str, list[str]] = {
    "上诉请求": [
        "上诉请求",
        "上诉人请求",
    ],
    "原审查明事实": [
        "原审法院审理查明",
        "原审法院查明",
        "一审法院查明",
        "原审查明",
        "一审查明",
        "原判查明",
    ],
    "二审查明事实": [
        "本院经审理查明",
        "本院审理查明",
        "经审理查明",
        "本院查明",
        "二审查明",
    ],
    "本院认为": [
        "本院认为",
    ],
    "判决结果": [
        "判决如下",
        "裁定如下",
        "判决：",
        "裁定：",
        "判决:",
        "裁定:",
    ],
}

# 字段的逻辑顺序（用于排序和兜底截断）
FIELD_ORDER = ["上诉请求", "原审查明事实", "二审查明事实", "本院认为", "判决结果"]

# 判决结果的结束标志（文书末尾的落款区域）
JUDGMENT_END_ANCHORS = [
    "如不服本判决",
    "如不服本裁定",
    "本判决为终审判决",
    "本裁定为终审裁定",
    "审判长",
    "审判员",
    "法官助理",
]


# ===================== 核心切片逻辑 =====================

@dataclass
class AnchorHit:
    field_name: str
    anchor:     str       # 命中的具体锚点文字
    start:      int       # 锚点在全文的起始 pos
    end:        int       # 锚点在全文的结束 pos（内容从这里开始）


def find_anchors(text: str) -> list[AnchorHit]:
    """
    对每个字段，找第一个命中的锚点，返回命中列表（按 start 排序）。
    二审查明要在原审查明之后，防止"本院查明"被误识别为原审内容。
    """
    hits: list[AnchorHit] = []
    first_yuanshen_end = 0

    for field_name in FIELD_ORDER:
        anchors = FIELD_ANCHORS[field_name]
        search_start = 0

        # 二审查明必须出现在原审查明锚点之后
        if field_name == "二审查明事实" and first_yuanshen_end > 0:
            search_start = first_yuanshen_end

        matched = None
        for anchor in anchors:
            m = re.search(re.escape(anchor), text[search_start:])
            if m:
                abs_start = search_start + m.start()
                abs_end   = search_start + m.end()
                # 跳过锚点后紧跟的冒号/空格
                skip = re.match(r'[\s：:]*', text[abs_end:])
                abs_end += skip.end() if skip else 0
                matched = AnchorHit(field_name, anchor, abs_start, abs_end)
                break

        if matched:
            hits.append(matched)
            if field_name == "原审查明事实":
                first_yuanshen_end = matched.end

    hits.sort(key=lambda h: h.start)
    return hits


def slice_sections(text: str) -> dict[str, str]:
    """
    主切片函数：
    用相邻锚点位置做区间截取，最后一个字段（判决结果）用落款锚点截断。
    """
    hits = find_anchors(text)
    if not hits:
        return {}

    sections: dict[str, str] = {}

    for i, hit in enumerate(hits):
        content_start = hit.end

        if i + 1 < len(hits):
            # 当前字段的内容到下一个锚点的起始位置为止
            content_end = hits[i + 1].start
        else:
            # 最后一个字段（通常是判决结果）：找落款截断
            content_end = len(text)
            for end_anchor in JUDGMENT_END_ANCHORS:
                m = re.search(re.escape(end_anchor), text[content_start:])
                if m:
                    candidate = content_start + m.start()
                    if candidate < content_end:
                        content_end = candidate

        content = text[content_start:content_end].strip()

        # 过滤明显过短的内容（锚点误命中）
        if len(content) >= 15:
            sections[hit.field_name] = content

    return sections


# ===================== LLM 兜底 =====================

def build_client() -> OpenAI:
    return OpenAI(
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASEURL
    )


def extract_with_llm(client: OpenAI, text: str, missing_fields: list[str]) -> dict[str, str]:
    fields_str = "、".join(missing_fields)
    prompt = (
        f"请从以下裁判文书中抽取字段：{fields_str}。\n"
        "要求：\n"
        "- 返回纯 JSON 对象，键为字段名，值为对应段落原文\n"
        "- 文书中没有该字段则值为空字符串\n"
        "- 不要输出任何解释或 markdown 代码块，只输出 JSON\n\n"
        f"文书全文（节选）：\n{text[:15000]}"
    )
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    raw = resp.choices[0].message.content.strip()
    raw = re.sub(r'^```(?:json)?\s*', '', raw)
    raw = re.sub(r'\s*```$', '', raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r'\{[\s\S]*\}', raw)
        if m:
            try:
                return json.loads(m.group())
            except Exception:
                pass
    print(f"  [WARN] LLM JSON parse failed: {raw[:200]}")
    return {}


# ===================== 质量校验 =====================

def is_valid(text: str, min_len: int = 15) -> bool:
    if not text or len(text.strip()) < min_len:
        return False
    chinese = len(re.findall(r'[\u4e00-\u9fa5]', text))
    return not (len(text) > 50 and chinese / len(text) < 0.2)


# ===================== 主流程 =====================

def process_one(doc: dict, client=None) -> dict:
    case_id  = doc.get("case_id", "")
    filename = doc.get("filename", "")
    text     = doc.get("text", "")

    out = {
        "case_id":  case_id,
        "filename": filename,
        "fields":   {f: "" for f in FIELD_ORDER},
        "source":   {f: "missing" for f in FIELD_ORDER},
    }

    # 1) 规则切片
    sections = slice_sections(text)
    for field_name in FIELD_ORDER:
        val = sections.get(field_name, "")
        if is_valid(val):
            out["fields"][field_name] = val
            out["source"][field_name] = "rule"

    # 2) LLM 补充（仅对 missing 字段）
    missing = [f for f in FIELD_ORDER if out["source"][f] == "missing"]
    if missing and client:
        print(f"  [{case_id}] LLM 补充: {missing}")
        try:
            llm_res = extract_with_llm(client, text, missing)
            for f in missing:
                val = llm_res.get(f, "").strip()
                if is_valid(val):
                    out["fields"][f] = val
                    out["source"][f] = "llm"
        except Exception as e:
            print(f"  [ERROR] LLM failed for {case_id}: {e}")

    return out


def main(use_llm: bool = True):
    client = build_client() if use_llm else None
    files  = glob(os.path.join(RAW_DIR, "*.json"))
    print(f"共 {len(files)} 个文件")

    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)

        result   = process_one(doc, client)
        case_id  = result["case_id"]
        out_path = os.path.join(OUT_DIR, case_id + ".json")

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        filled = sum(1 for s in result["source"].values() if s != "missing")
        status = "  ".join(f"{k}={v}" for k, v in result["source"].items())
        print(f"[{case_id}] {filled}/{len(FIELD_ORDER)}  {status}")


# ===================== 调试工具 =====================

def debug_slice(text: str):
    """
    直接打印切片结果，方便单文件调试。
    用法: python extract_fields.py path/to/file.json
    """
    hits = find_anchors(text)
    print("=== 锚点命中 ===")
    for h in hits:
        print(f"  [{h.field_name}]  锚点='{h.anchor}'  pos={h.start}")

    print("\n=== 切片结果 ===")
    sections = slice_sections(text)
    for field_name in FIELD_ORDER:
        content = sections.get(field_name, "【未找到】")
        preview = content[:120].replace("\n", " ")
        print(f"\n[{field_name}] ({len(content)}字)")
        print(f"  {preview}...")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        # 单文件调试: python extract_fields.py path/to/raw_json/xxx.json
        with open(sys.argv[1], encoding="utf-8") as f:
            doc = json.load(f)
        debug_slice(doc.get("text", ""))
    else:
        main(use_llm=True)