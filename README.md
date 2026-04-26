# Court_RAG

小型RAG demo，提供法院内部使用，根据提供的上诉请求和相关事实搜索相关判决案例。

功能
- 文书批量导入（PDF/DOCX/TXT）并提取纯文本
- 基于规则 + 可选 LLM 的字段抽取（上诉请求、起诉请求、一审查明事实、二审查明事实、事实认定、本院认为、判决结果、责任划分）
- 对关键字段进行 embedding 并使用 FAISS 建立向量索引
- 提供示例查询：根据上诉请求 + 一审查明事实 检索相关判例

注意：本仓库为 demo 示例，请在法院内网合规策略下替换模型与外部服务（如 OpenAI）。

快速开始

1. 克隆仓库

   git clone https://github.com/hyblicc/Court_RAG.git
   cd Court_RAG

2. 准备 Python 环境并安装依赖

   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt

3. 放置要处理的文书到 data/input_files（支持 pdf/docx/txt）
4. 运行示例流程

   # 提取文本
   python ingest.py

   # 抽取字段（若要使用 OpenAI，请设置 OPENAI_API_KEY 环境变量）
   export OPENAI_API_KEY=your_key_here
   python extract_fields.py

   # embedding 并建立 FAISS 索引
   python embed_and_index.py

   # 查询示例
   python query.py

文件说明
- ingest.py: 将 PDF/DOCX/TXT 提取为 JSON 文本
- extract_fields.py: 规则 + 可选 LLM 抽取指定字段并输出结构化 JSON
- embed_and_index.py: 使用 sentence-transformers 对关键字段做 embedding 并用 FAISS 建立索引，metadata 存 SQLite
- query.py: 根据上诉请求和一审查明事实做加权 embedding 检索并返回相关判例

安全与合规
- 若不允许外发数据，请不要启用 OpenAI API；改用本地 embedding 模型与本地 LLM
- 索引文件与 metadata 为敏感数据，请限制访问权限并启用磁盘加密

下一步建议
- 若需要，我可以把字段抽取的 LLM 部分改为本地模型示例（transformers/ONNX）或把项目打包成 Docker 镜像并给出 CI/CD 配置。

