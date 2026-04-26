#!/usr/bin/env python3
"""
把目录下的 pdf/docx/txt -> 提取纯文本，输出到 ./data/raw_json/ 每个文书一个 json 文件:
{
  "case_id": "...",
  "filename": "...",
  "text": "全文文本"
}
"""
import os, json
import pdfplumber
import docx2txt

INPUT_DIR = "data/input_files"
OUT_DIR = "data/raw_json"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(INPUT_DIR, exist_ok=True)


def extract_pdf(path):
    text_parts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text_parts.append(page.extract_text() or "")
    return "\n".join(text_parts)


def extract_docx(path):
    return docx2txt.process(path) or ""


def extract_txt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def main():
    for fname in os.listdir(INPUT_DIR):
        path = os.path.join(INPUT_DIR, fname)
        if not os.path.isfile(path):
            continue
        lower = fname.lower()
        try:
            if lower.endswith(".pdf"):
                text = extract_pdf(path)
            elif lower.endswith(".docx") or lower.endswith(".doc"):
                text = extract_docx(path)
            elif lower.endswith(".txt"):
                text = extract_txt(path)
            else:
                print("skip", fname)
                continue
            case_id = os.path.splitext(fname)[0]
            out = {"case_id": case_id, "filename": fname, "text": text}
            with open(os.path.join(OUT_DIR, case_id + ".json"), "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=2)
            print("extracted", fname)
        except Exception as e:
            print("failed to extract", fname, e)


if __name__ == "__main__":
    main()
