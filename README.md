![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agent_Framework-orange)
![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-green)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector_DB-red)
<p align="center">
  <img alt="Agentic RAG for Dummies 项目标志" src="assets/logo.png" width="350px">
</p>

<h1 align="center">Agentic RAG for Dummies</h1>

<p align="center">
  <strong>使用 LangGraph 构建模块化 Agentic RAG 系统，支持对话记忆、文档检索和问题澄清</strong>
</p>

<p align="center">
  <a href="#项目简介">项目简介</a> •
  <a href="#工作流程">工作流程</a> •
  <a href="#技术栈">技术栈</a> •
  <a href="#快速开始">快速开始</a> •
  <a href="project/README.md">模块化项目指南</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/LangGraph-1.2%2B-orange?logo=langchain&logoColor=white" alt="LangGraph"/>
  <img src="https://img.shields.io/badge/向量数据库-Qdrant-DC244C" alt="Qdrant"/>
  <img src="https://img.shields.io/badge/本地模型-Ollama-black" alt="Ollama"/>
</p>

<p align="center">
  <img alt="Agentic RAG 使用演示" src="assets/demo.gif" width="650px">
</p>

## 项目简介

这是一个面向本地文档的 Agentic RAG（检索增强生成）示例项目。用户可以上传 PDF 或 Markdown 文件，建立本地知识库，再通过对话界面向知识库提问。系统会检索文档证据，并由语言模型整理答案。

项目同时包含交互式学习 Notebook 和可运行的模块化应用。若想直接使用应用，请阅读[模块化项目指南](project/README.md)；若想逐步学习 RAG 工作流，可以查看 `notebooks/` 下的示例。

## 主要能力

| 能力 | 说明 |
|---|---|
| 文档管理 | 上传 PDF 或 Markdown，转换、分块并建立索引 |
| 父子分块 | 使用小型子块进行精确检索，再读取较大的父块补充上下文 |
| 混合检索 | 结合稠密向量语义检索和 BM25 稀疏检索 |
| Agent 工作流 | 使用 LangGraph 编排问题改写、检索、工具调用和答案汇总 |
| 对话记忆 | 总结较早的对话内容，支持连续追问 |
| 问题澄清 | 问题存在未解决的指代时，先向用户请求补充信息 |
| 上下文压缩 | 控制多轮检索时的上下文长度 |
| 可观测性与评估 | 可选接入 Langfuse；评估 Notebook 使用 RAGAS |

## 工作流程

```text
上传 PDF / Markdown
        ↓
PDF 转换为 Markdown
        ↓
按标题生成父块，再切分子块
        ↓
稠密向量 + BM25 索引写入本地 Qdrant
        ↓
用户提问 → 对话摘要 → 问题改写 / 澄清
        ↓
Agent 检索证据、按需读取父块并压缩上下文
        ↓
汇总答案并流式显示
```

## 技术栈

| 技术 | 用途 |
|---|---|
| Python | 应用实现语言 |
| Gradio | 文档管理与聊天网页界面 |
| LangChain | 连接语言模型、嵌入模型和检索工具 |
| LangGraph | 编排状态化 Agent 工作流 |
| Ollama | 默认的本地聊天模型运行环境 |
| Qdrant | 本地向量数据库 |
| Hugging Face Embeddings / FastEmbed | 稠密与稀疏向量编码 |
| PyMuPDF4LLM | PDF 转 Markdown |
| Langfuse | 可选的调用链观测 |
| RAGAS | Notebook 中的检索与回答质量评估 |

## 快速开始

### 环境要求

- Python 3.11 或更高版本
- [Ollama](https://ollama.com/) 并确保服务正在运行
- 首次运行需要网络连接，以下载聊天模型和文本嵌入模型

### Windows

在仓库根目录运行：

```powershell
.\start.bat
```

启动脚本会创建 Python 虚拟环境并安装依赖。如果 Ollama 已启动但尚未安装模型，脚本会尝试下载默认模型 `llama3.1:8b`。也可以手动执行：

```powershell
ollama pull llama3.1:8b
```

### Linux / macOS

启动 Ollama 服务后，在仓库根目录运行：

```bash
chmod +x start.sh
./start.sh
```

### 使用应用

启动完成后访问 <http://127.0.0.1:7860>：

1. 在“文档管理”页面上传 PDF 或 Markdown 文件。
2. 点击“添加文档”，等待转换和索引完成。
3. 切换到“对话”页面开始提问。

完整安装说明、配置项、常见问题和 Docker 部署步骤见[模块化项目指南](project/README.md)。

## 模型配置

聊天模型默认使用 Ollama 的 `llama3.1:8b`。可以在 `project/.env` 中设置 `OLLAMA_MODEL` 指定其他模型；该模型须能在当前 Ollama 环境中使用。启动脚本只会在本机还没有任何模型时尝试下载配置的模型。

嵌入模型、检索阈值、分块大小和本地数据目录等配置位于 `project/config.py`。更换嵌入模型后需要清空旧索引并重新导入文档。

## 项目目录

```text
project/
├── app.py                 # 应用入口
├── config.py              # 模型与检索配置
├── document_chunker.py    # 父子分块
├── core/                  # RAG 系统、文档管理、聊天和观测
├── db/                    # Qdrant 与父块存储
├── rag_agent/             # LangGraph 工作流、节点、工具和提示词
└── ui/                    # Gradio 界面

notebooks/                 # 教学、评估和可观测性 Notebook
```

## 本地数据与隐私

文档转换结果、父块内容和 Qdrant 索引默认保存在本地项目目录。运行时仍可能需要联网下载模型；启用 Langfuse 后，相关调用链数据会发送到配置的 Langfuse 服务。请根据自己的隐私和部署要求配置服务。

## 许可证

本项目基于 [MIT License](LICENSE) 发布。

## 中文端到端评测

从仓库根目录使用项目的 Python 环境运行。固定语料取自 `project/test` 的五份 Markdown。八个案例覆盖简单事实、跨文档、多轮追问和无答案，每类各有一道开发题和一道留出题。金标要点和原文摘录位于 `evaluation/cases.json`。原有 RAGAS notebook 仍可用于其配套教程语料。

```sh
python project/evaluate.py --check
python project/evaluate.py --split dev --output evaluation/runs/dev-01
python project/evaluate.py --failed-from evaluation/runs/dev-01/results.jsonl --output evaluation/runs/regression-01
python project/evaluate.py --split holdout --output evaluation/runs/holdout-01
```

第一条命令只核对标注。模型评测使用本地 Ollama、项目配置中的稠密和稀疏嵌入模型，并在新的输出目录里重建独立索引。默认比较一次混合检索生成（`baseline`）与应用当前的证据评估闭环（`evidence_agent`）。`agent` 保留旧版 Agent 流程，便于复核历史报告。可用 `--case remote` 跑单题。用开发题调试，冻结改动后再运行留出题。

### 对比新旧 Agent

在对话里展开结论下方的「查看原文」，可以核对检索时实际返回的片段、引用句和工具调用 ID。再展开同一条回答的「执行记录」，按调用 ID 可找到子问题、检索参数、返回的证据 ID、补查原因和停止条件。来源使用检索时的快照，文档更新后仍可核对该次回答。

证据 ID 由片段类型、文件名、父块 ID 和片段正文计算。同一片段在不同请求中可复用证据 ID，每次取回它的工具调用有独立的调用 ID；展开父块时另记子块与父块的对应关系。启用终端执行日志后可按请求 ID 查找「证据检索轨迹」。已配置 Langfuse 时，同一请求 ID 也是 Langfuse trace ID，可在该 trace 的工具输出中核对证据和调用。离线评测的 `results.jsonl` 在各轮保存 `citations` 和 `trace`，可在本地复盘。

```sh
python project/evaluate.py --mode agent evidence_agent --split dev --output evaluation/runs/compare-01
```

问题改写时，模型为每个独立子问题列出待查事实。第一次搜索后，模型从新片段中为这些事实选择引文。程序核对片段编号和逐字原文，再用单独的模型调用检查引文是否回答了对应事项，并核对答案摘录确实在引文内。剩余缺口触发定向搜索或读取相关父块，每个子问题独立计数。证据齐全时停止检索。单个子问题只有一项待查事实、首轮即获支持且引文本身足以作答时，直接返回引文及来源。预算用尽或没有新的查询时，回答列出已找到的证据和未确认事项。

在 `results.jsonl` 的 `research` 中可以看到每个子问题的事实清单、证据、各次调用、仍缺的要点和停止原因。`summary.json` 的 `paired_cases` 对齐同一道题的两次评分，列出新增或丢失的金标要点、工具调用差和耗时差。`facts_found_after_first_call` 统计补查中新获得证据的计划项；计划项由 Agent 生成，金标要点由题库提供，两者应分别解读。

#### 四道开发题的实测结果

本机用 `granite4.1:8b` 分批运行新旧 Agent，保持语料、检索配置和题目一致。表中结论逐条对照实际回答和原文核查。多轮题按最后一问计数。

| 案例 | 旧版工具调用 | 新版工具调用 | 实际回答与证据 |
|---|---:|---:|---|
| 每月远程办公上限 | 1 | 1 | 两版均答对 6 天。新版首轮找到直接引文。 |
| 远程申请与报销期限 | 4 | 3 | 两版均答对。新版首轮确认提前一天申请，随后展开差旅政策父块，补齐 7 个自然日的报销期限。 |
| 追问其他城市的住宿上限 | 2 | 1 | 旧版查到 API 网关资料并漏答。新版将追问补全为住宿上限问题，首轮找到每晚 500 元。自动裁判误将旧版判对。 |
| 遥控器原配电池型号 | 3 | 4 | 手册没有给出型号。旧版回答 CR2025，新版补查后明确说明资料不足。自动裁判误将新版的拒答判错。 |

本次核对中，旧版答对 2/4，新版答对 4/4，工具调用合计分别为 10 次和 9 次。新版通过补查找回一个首轮缺失的计划项（报销期限）。相比旧版新增的正确回答来自一次追问消歧和一次正确拒答。对于对象、条件均明确、一个引文即可完整回答的事实查询，首轮取证成功即可结束。分题型各只有一个开发案例，留出集尚待独立验证。

- `manifest.json` 记录实际模型、检索配置、案例 ID 和输入文件哈希。
- `results.jsonl` 逐题记录各轮答案、工具返回的证据、必需证据命中情况、耗时、工具调用数，以及裁判分解的事实断言和要点判定。默认由同一本地模型评分，可用 `--judge` 指定另一已安装模型。复核错题和疑似误判时可直接对照原文。
- `summary.json` 提供总体、分题型和分数据集结果。证据召回率按来源与标注摘录匹配，对必需证据做微平均。答案需覆盖全部要点且事实均有依据才计正确；无答案题需明确拒答。无依据断言率按裁判识别的事实断言数计算。没有适用分母的指标写为 `null`。
- 多轮题用同一会话实际执行所有轮次，只评最后一问，支持证据可来自前序轮。P95 使用完成推理请求的最近秩，耗时和调用数均取最后一轮，排除建库及裁判耗时。执行或评分错误保留在结果里，正确率计为失败并返回非零退出码。小题集的 P95 和正确率适合逐例回归，展示时应一并报告样本数。
