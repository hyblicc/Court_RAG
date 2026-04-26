#!/usr/bin/env python3
"""
用规则+LLM 抽取目标字段：
目标字段 = ["上诉请求","起诉请求","一审查明事实","二审查明事实","事实认定","本院认为","判决结果","责任划分"]
输出到 data/records/<case_id>.json 包含每个字段文本与抽取来源（rule/llm）
"""
import re, os, json
from glob import glob

RAW_DIR = "data/raw_json"
OUT_DIR = "data/records"
os.makedirs(OUT_DIR, exist_ok=True)

FIELDS = ["上诉请求","起诉请求","一审查明事实","二审查明事实","事实认定","本院认为","判决结果","责任划分"]

# 规则抽取：按常见标题分割
def rule_extract(text):
    parts = {}
    # 使用简单的标题分割：标题后面接换行或冒号
    # 为避免过长开销，限制文本长度用于规则抽取
    sample = text
    pattern = "(" + "|".join([re.escape(f) for f in FIELDS]) + r")\s*[:：]?")
    # 找到标题位置并 split
    try:
        splits = re.split(pattern, sample)
    except Exception:
        return parts
    # re.split 会产生 [pre, title1, content1, title2, content2, ...]
    if not splits:
        return parts
    i = 1
    while i+1 < len(splits):
        title = splits[i].strip()
        content = splits[i+1]
        if title in FIELDS:
            parts[title] = content.strip()
        i += 2
    return parts


# 可选：当规则抽取失败时，调用 LLM 进行结构化抽取
# 示例：OpenAI ChatCompletion（可替换为本地模型）
def extract_with_openai(text, openai_api_key):
    import openai
    openai.api_key = openai_api_key
    prompt = f"""请从以下裁判文书全文中抽取字段：{','.join(FIELDS)}。返回 JSON，键为字段名，值为对应段落（如果文书中无该字段，值为空字符串）。全文如下：
""" + text[:20000]
    resp = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        messages=[{"role":"user", "content": prompt}],
        temperature=0
    )
    content = resp["choices"][0]["message"]["content"]
    try:
        return json.loads(content)
    except Exception:
        m = re.search(r"(\{.*\})", content, re.S)
        if m:
            try:
                return json.loads(m.group(1))
            except:
                pass
    return {}


def main(openai_api_key=None):
    for path in glob(os.path.join(RAW_DIR, "*.json")):
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
        text = doc.get("text", "")
        out = {"case_id": doc.get("case_id"), "filename": doc.get("filename"), "fields": {}, "source": {}}
        # 1) 规则抽取
        rule_res = rule_extract(text)
        for f in FIELDS:
            if f in rule_res and len(rule_res[f])>20:
                out["fields"][f] = rule_res[f]
                out["source"][f] = "rule"
            else:
                out["fields"][f] = ""
                out["source"][f] = "missing"
        # 2) 对于 missing 或非常短的字段，调用 LLM（可选择批量或人工审核）
        need_llm = [f for f,s in out["source"].items() if s=="missing"]
        if need_llm and openai_api_key:
            try:
                llm_res = extract_with_openai(text, openai_api_key)
                for f in need_llm:
                    if f in llm_res and len(llm_res[f].strip())>0:
                        out["fields"][f] = llm_res[f].strip()
                        out["source"][f] = "llm"
            except Exception as e:
                print("LLM extraction failed for", doc.get("case_id"), e)
        # 保存
        with open(os.path.join(OUT_DIR, doc.get("case_id")+".json"), "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print("extracted fields", doc.get("case_id"))


if __name__ == "__main__":
    import sys
    key = os.environ.get("OPENAI_API_KEY", None)
    main(openai_api_key=key)
