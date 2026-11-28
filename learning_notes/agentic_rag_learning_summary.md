# Agentic RAG 项目学习总结

## 学习路线

按“先理解概念，再看实现，最后串成完整链路”的顺序学习：

1. RAG 基础概念
2. 项目全景与数据流向
3. 入口与配置
4. 文档处理与父子分块
5. 向量数据库与混合检索
6. Agent 工作流
7. 用户界面
8. RAG 系统总调度与对话接口

---

## 阶段 1：RAG 基础概念

### RAG 是什么

RAG（Retrieval-Augmented Generation，检索增强生成）解决的核心问题是：大模型不了解私有文档，直接回答容易“编造”。

RAG 的基本流程：

1. 从本地知识库检索出与问题最相关的文档片段。
2. 把片段和用户问题一起交给大模型。
3. 模型基于真实证据生成回答。

比喻：大模型是聪明但不了解公司内部资料的专家；检索是把相关资料递给专家；RAG 是专家看完资料后再回答。

### Agentic RAG 是什么

普通 RAG 通常是“检索一次，然后回答”的直线流程。

Agentic RAG 引入了智能体思路：

- 问题不清楚时，先结合上下文改写，必要时向用户澄清。
- 检索结果不足时，可以继续检索或读取更完整的上下文。
- 超出限制时，基于已有证据兜底回答。

在这个项目里，Agent 工作流由 LangGraph 编排。

### 本阶段结论

- RAG 通过“先检索、再生成”减少幻觉。
- Agentic RAG 让模型从被动回答者变成能判断、能追问、能继续行动的主动流程管理者。

---

## 阶段 2：项目全景与数据流向

### 目录职责

```text
project/
├── app.py                 # 应用入口
├── config.py              # 配置中心
├── document_chunker.py    # 父子分块算法
├── core/                  # 总调度、文档管理、对话接口
├── db/                    # Qdrant 向量库和父块 JSON 存储
├── rag_agent/             # LangGraph 工作流
└── ui/                    # Gradio 界面
```

### 文档入库数据流

```text
用户上传 PDF / Markdown
→ ui/gradio_app.py 接收上传
→ core/rag_system.py 提供系统能力
→ core/document_manager.py 管理文档生命周期
→ document_chunker.py 生成父块和子块
→ db/parent_store_manager.py 保存父块
→ db/vector_db_manager.py 将子块写入 Qdrant
```

### 对话数据流

```text
用户在 Gradio 输入问题
→ core/chat_interface.py 调用 Agent 图
→ rag_agent/graph.py 执行工作流
→ nodes.py 中的节点理解问题、检索、生成
→ db/ 中的组件提供检索能力
→ 结果流式显示到界面
```

### 模块分工比喻

| 模块 | 职责 | 比喻 |
|---|---|---|
| `db/` | 存储与检索 | 图书馆 |
| `rag_agent/` | 理解、决策、生成 | 专家 |
| `core/` | 调度与管理 | 管理员 |
| `ui/` | 展示与交互 | 前台窗口 |
| `config.py` | 集中配置 | 设置面板 |

---

## 阶段 3：入口与配置

### 入口：project/app.py

`app.py` 做四件事：

1. 把 `project/` 加入 Python 模块搜索路径。
2. 使用 `python-dotenv` 加载 `.env` 环境变量。
3. 过滤 OpenTelemetry 的已知无关警告。
4. 调用 `create_gradio_ui()` 创建界面，并启动 Web 服务。

`if __name__ == "__main__":` 的含义：

- 直接运行 `python app.py` 时执行启动逻辑。
- 被其他文件导入时不执行启动逻辑。

### 配置：project/config.py

配置中心集中管理模型、路径、检索、Agent、分块和观测参数。

#### 目录配置

| 配置 | 用途 |
|---|---|
| `MARKDOWN_DIR` | 保存 PDF 转换出的 Markdown |
| `PARENT_STORE_PATH` | 保存父块 JSON |
| `QDRANT_DB_PATH` | 保存 Qdrant 本地数据 |

#### 模型配置

| 配置 | 用途 |
|---|---|
| `DENSE_MODEL = "Qwen/Qwen3-Embedding-0.6B"` | 稠密语义向量模型 |
| `SPARSE_MODEL = "Qdrant/bm25"` | 稀疏关键词向量模型 |
| `LLM_MODEL` | Ollama 聊天模型 |
| `LLM_TEMPERATURE = 0` | 降低随机性，使回答更稳定 |
| `LLM_SEED = 42` | 固定随机种子，提高可复现性 |

#### 检索与 Agent 配置

| 配置 | 含义 |
|---|---|
| `RETRIEVAL_SCORE_THRESHOLD = 0.4` | 相似度低于该值的结果被过滤 |
| `DEFAULT_RETRIEVAL_K = 7` | 每次最多返回 7 个相关子块 |
| `MAX_TOOL_CALLS = 8` | 单次问答最多调用 8 次工具 |
| `MAX_ITERATIONS = 10` | Agent 最多循环 10 轮 |
| `GRAPH_RECURSION_LIMIT = 50` | 图执行总步数上限 |
| `MAIN_HISTORY_MESSAGES_TO_KEEP = 4` | 保留最近 4 条对话，旧对话压缩成摘要 |
| `BASE_TOKEN_THRESHOLD = 2000` | 检索上下文超过阈值时压缩 |

#### 分块配置

| 配置 | 含义 |
|---|---|
| `CHILD_CHUNK_SIZE = 500` | 子块约 500 字符，用于精确检索 |
| `CHILD_CHUNK_OVERLAP = 100` | 相邻子块重叠 100 字符，防止关键句被切断 |
| `MIN_PARENT_SIZE = 2000` | 父块最小长度，保证上下文完整 |
| `MAX_PARENT_SIZE = 4000` | 父块最大长度，避免语义模糊 |

### `.env` 与 `config.py` 的区别

- `.env` 存放私密或环境相关配置，例如 API key、Langfuse 开关。
- `config.py` 存放项目参数，可以随项目版本维护和调整。

---

## 阶段 4：文档处理与父子分块

### 总体流程

```text
上传 PDF / Markdown
→ 统一转换为 Markdown
→ 按标题切父块
→ 合并太小父块
→ 拆分太大父块
→ 清理剩余小块
→ 为每个父块切子块
→ 父块存 JSON
→ 子块存 Qdrant
```

### document_manager.py

`DocumentManager` 是文档总管家，核心方法是 `add_documents`。

它处理：

1. 只接受 `.pdf` 和 `.md`。
2. 如果同名 Markdown 已存在，跳过，避免重复入库。
3. Markdown 直接复制；PDF 通过 PyMuPDF4LLM 转成 Markdown。
4. 调用 `DocumentChunker` 生成父块和子块。
5. 父块写入 `parent_store/`。
6. 子块写入 Qdrant。
7. 失败时回滚：删除已保存父块和已生成 Markdown，避免半成品数据。

### document_chunker.py

`DocumentChunker` 负责父子分块。

#### 为什么要父子分块

| 类型 | 大小 | 作用 |
|---|---|---|
| 子块 | 约 500 字符 | 向量语义清晰，便于精确检索 |
| 父块 | 2000-4000 字符 | 上下文完整，便于模型理解 |

流程比喻：

1. 子块像目录卡片，短小、精确。
2. 父块像完整章节，信息完整。
3. 检索时先命中子块，再根据 `parent_id` 找到父块。

#### 按标题切父块

```python
MarkdownHeaderTextSplitter(
    headers_to_split_on=config.HEADERS_TO_SPLIT_ON,
    strip_headers=False
)
```

按 Markdown 的 `#`、`##`、`###` 切分，保证父块边界尽量与文档结构一致。

#### 合并小块

如果某章节少于 2000 字符，就合并到相邻内容中，保证上下文足够。

#### 拆分大块

如果某章节超过 4000 字符，就继续拆分，避免向量表示过于模糊。

#### 清理小块

`__clean_small_chunks` 处理剩余小块：

- 尽量并入前一个或后一个父块。
- 必要时用 `__rebalance_pair` 重新平衡相邻两块。

#### 生成子块

```python
RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
```

递归切分优先保持段落、句子完整；重叠 100 字符减少关键信息被切断的风险。

每个父块生成唯一 `parent_id`，例如：

```text
readme_p0
readme_p1
faq_p0
```

父块的 `source` 和 `parent_id` 元数据会传递给子块，因此子块知道自己的父块是谁。

### 本阶段关键理解

- 子块解决“找得准”。
- 父块解决“看得全”。
- 重叠减少切分边界导致的信息丢失。
- 失败回滚保证知识库不会出现半成品状态。
---
## 阶段 5：向量数据库与混合检索

### 向量检索原理

嵌入模型把文字变成一串数字，即向量。向量像一个“语义指纹”：

- 意思相近的文字，向量距离更近。
- 意思无关的文字，向量距离更远。

检索时：

1. 离线阶段：把子块转成向量存入数据库。
2. 在线阶段：把用户问题也转成向量。
3. 在数据库中找出离问题最近的若干子块。

### 稠密向量与稀疏向量

| 类型 | 模型 | 特点 | 擅长 |
|---|---|---|---|
| 稠密向量 | Qwen/Qwen3-Embedding-0.6B | 每个维度都有值，表达整体语义 | 同义改写、语义匹配 |
| 稀疏向量 | Qdrant/bm25 | 大多数位置为 0，少数位置对应关键词 | 专有名词、函数名、精确匹配 |

为什么两个都要：

- 只用稠密：可能漏掉冷门专有名词。
- 只用稀疏：不能理解“部署”和“安装”这种语义相近表达。
- 混合检索：语义和关键词互补，结果更稳。

### Qdrant 集合

`VectorDbManager` 使用本地 Qdrant：

```python
QdrantClient(path=config.QDRANT_DB_PATH)
```

创建集合时指定：

```python
VectorParams(
    size=expected_size,
    distance=Distance.COSINE
)
```

- `size` 是稠密向量维度。
- `Distance.COSINE` 使用余弦相似度，主要比较方向，较少受文本长度影响。
- 集合同时配置稀疏向量字段 `sparse`。

### 维度校验

如果集合已存在，但旧向量维度与新嵌入模型维度不同，项目直接报错，要求清空重建。原因是不同维度的向量无法直接比较。

### 混合检索

```python
QdrantVectorStore(
    client=...,
    collection_name=...,
    embedding=dense_embeddings,
    sparse_embedding=sparse_embeddings,
    retrieval_mode=RetrievalMode.HYBRID,
    sparse_vector_name="sparse"
)
```

`HYBRID` 表示同时执行：

1. 稠密语义检索。
2. 稀疏关键词检索。

两组结果会融合排序。常见融合方式是 RRF（Reciprocal Rank Fusion）：

- 每个结果按名次贡献分数。
- 在两个列表中都出现的子块，分数相加，排名更容易靠前。

### top-k

`top-k` 就是“取前 k 名”。

项目配置：

```python
DEFAULT_RETRIEVAL_K = 7
```

检索会先按相似度排序，再取前 7 个；同时低于 `RETRIEVAL_SCORE_THRESHOLD = 0.4` 的结果会被过滤。

- 取太少：可能漏掉关键证据。
- 取太多：不相关内容混入，浪费上下文，干扰模型。
- 取 7 个：在覆盖面和噪声之间取平衡。

### 父块存储

`ParentStoreManager` 用 JSON 文件保存父块：

```text
parent_store/
├── readme_p0.json
├── readme_p1.json
└── faq_p0.json
```

每个文件结构类似：

```json
{
  "page_content": "完整父块内容",
  "metadata": {
    "source": "readme.pdf",
    "parent_id": "readme_p1"
  }
}
```

父块不用 Qdrant，因为父块不需要向量搜索，只需要按 `parent_id` 精确读取。JSON 文件简单、直观、读取快。

### 两套存储如何配合

```text
Agent 调用 search_child_chunks
→ Qdrant 混合检索子块
→ 返回子块内容和 parent_id
→ Agent 判断上下文不足
→ 调用 retrieve_parent_chunks(parent_id)
→ ParentStoreManager 读取对应 JSON 父块
→ 模型基于完整父块回答
```

一句话总结：

> Qdrant 负责“找得准”，parent_store 负责“看得全”。

---

## 阶段 6：Agent 工作流

### LangGraph 核心概念

| 概念 | 比喻 | 项目位置 |
|---|---|---|
| StateGraph | 工厂设计图 | `graph.py` |
| State | 共享传送带 | `graph_state.py` |
| Node | 工位 | `nodes.py` |
| Edge | 轨道和路由规则 | `edges.py` |
| Tool | 工具设备 | `tools.py` |
| Subgraph | 子流水线 | Agent 内层图 |
| Checkpointer | 执行台账 | `InMemorySaver` |

### 两层工作流结构

项目不是单层图，而是外层图嵌套内层图。

#### 外层图：对话级流程

```text
START
→ summarize_history
→ rewrite_query
→ 问题不清楚：request_clarification
→ 问题清楚：agent 子图
→ aggregate_answers
→ END
```

`summarize_history` 压缩旧对话，控制记忆长度。

`rewrite_query` 理解当前问题，结合历史改写问题；不清楚就要求澄清。

问题清楚后，可能被拆成多个检索问题，每个问题进入一个 Agent 子图。

#### 内层图：单问题 Agent 循环

```text
START
→ orchestrator
→ 需要工具：tools
→ tools 后：should_compress_context
→ 上下文太长：compress_context
→ 回到 orchestrator
→ 不需要工具：collect_answer
→ 超出限制：fallback_response
→ collect_answer
→ END
```

`orchestrator` 是 Agent 大脑，决定是否调用工具、是否继续检索、是否生成答案。

`tools` 真正执行检索。

`should_compress_context` 检查 token 是否超限。

`compress_context` 压缩过多检索内容。

`fallback_response` 在超出迭代或工具次数限制时兜底。

`collect_answer` 收集当前子问题答案。

`aggregate_answers` 把多个子答案合并成最终回答。

### State 共享状态

外层 `State` 关注对话级信息：

| 字段 | 含义 |
|---|---|
| `messages` | 对话消息列表 |
| `questionIsClear` | 问题是否清楚 |
| `conversation_summary` | 旧对话摘要 |
| `pendingQuery` | 等待澄清的问题 |
| `pendingClarifications` | 用户补充的信息 |
| `rewrittenQuestions` | 改写后的检索问题 |
| `agent_answers` | 各子问题答案 |

内层 `AgentState` 关注单问题研究过程：

| 字段 | 含义 |
|---|---|
| `question` | 当前子问题 |
| `context_summary` | 压缩后的检索上下文 |
| `retrieval_keys` | 已检索过的内容标记 |
| `retrieved_contexts` | 已获得的证据 |
| `final_answer` | 当前子问题答案 |
| `tool_call_count` | 累计工具调用次数 |
| `iteration_count` | 累计循环轮数 |

`Annotated` 定义合并策略，例如：

```python
tool_call_count: Annotated[int, operator.add]
```

表示多次更新时累加，而不是覆盖。

### 工具

项目有两个检索工具。

#### search_child_chunks

- 在 Qdrant 中搜索子块。
- 使用混合检索。
- 返回父块 ID、文件名和子块内容。
- 这是第一步检索。

#### retrieve_parent_chunks

- 根据 `parent_id` 读取完整父块。
- 仅在子块信息不够时使用。
- 提供更完整上下文。

### 条件路由

`route_after_rewrite`：

- 问题不清楚 → `request_clarification`。
- 问题清楚 → 将每个改写后的问题发送给 Agent 子图。

`route_after_orchestrator_call`：

- 没有工具调用 → `collect_answer`。
- 超出 `MAX_ITERATIONS` 或 `MAX_TOOL_CALLS` → `fallback_response`。
- 否则 → `tools`。

### 完整例子

用户第一轮问：

> 这个项目用什么向量数据库？

流程：

1. `summarize_history` 基本不需要压缩。
2. `rewrite_query` 改写为“Agentic RAG 项目使用什么向量数据库”。
3. `orchestrator` 调用 `search_child_chunks`。
4. Qdrant 混合检索返回相关子块。
5. `orchestrator` 判断证据足够。
6. `collect_answer` 收集答案。
7. `aggregate_answers` 汇总并返回。

用户第二轮问：

> 那它是本地运行还是云端运行？

系统会结合上一轮历史，把“它”理解成“Qdrant”，再改写、检索、回答。

### Agent 安全机制

| 机制 | 作用 |
|---|---|
| `MAX_ITERATIONS = 10` | 防止无限思考 |
| `MAX_TOOL_CALLS = 8` | 防止无限调用工具 |
| `GRAPH_RECURSION_LIMIT = 50` | 防止图执行死循环 |
| `compress_context` | 防止上下文过长 |
| `fallback_response` | 超限时基于已有证据兜底 |

---

## 阶段 7：用户界面

### Gradio 的定位

Gradio 让开发者主要用 Python 就能生成网页界面，不需要手写 HTML/CSS/JavaScript。

它负责：

1. 启动 Web 服务。
2. 渲染界面控件。
3. 捕获用户操作。
4. 调用 Python 回调函数。
5. 把函数返回内容更新到界面。

### create_gradio_ui 的三个步骤

```python
rag_system = RAGSystem()
rag_system.initialize()

doc_manager = DocumentManager(rag_system)
chat_interface = ChatInterface(rag_system)
```

这里体现依赖注入：核心组件创建一次，再传给需要它的模块，避免重复创建和重复连接。

### 事件处理函数

| 函数 | 触发时机 | 作用 |
|---|---|---|
| `upload_handler` | 点击“添加文档” | 调用 `doc_manager.add_documents()` |
| `clear_handler` | 点击“清空全部” | 调用 `doc_manager.clear_all()` |
| `chat_handler` | 发送聊天消息 | 调用 `chat_interface.chat()` |
| `clear_chat_handler` | 清空聊天 | 调用 `chat_interface.clear_session()` |

### 界面结构

界面有两个标签页。

文档管理页：

```text
上传文件框
[添加文档]
知识库文档列表
[刷新列表] [清空全部]
```

对话页：

```text
聊天窗口
输入框 [发送] [停止生成]
```

### 事件绑定句式

```python
add_btn.click(upload_handler, [files_input], [files_input, file_list])
```

可以记成：

```text
控件.事件(执行函数, 输入控件列表, 输出控件列表)
```

这行代码含义：

1. 用户点击“添加文档”按钮。
2. Gradio 把 `files_input` 里的文件传给 `upload_handler`。
3. 函数处理完成后返回两个值。
4. 第一个值更新 `files_input`，通常清空上传框。
5. 第二个值更新 `file_list`，刷新文档列表。

### 流式输出：yield

```python
def chat_handler(msg, hist):
    for chunk in chat_interface.chat(msg, hist):
        yield chunk
```

`return` 是一次性返回；`yield` 可以多次交付数据。

聊天模型生成答案是逐个 token 产生的。使用 `yield` 后：

```text
模型生成“这个” → 界面显示“这个”
模型生成“项目” → 界面显示“这个项目”
模型生成“使用” → 界面显示“这个项目使用”
```

这就是打字机效果，能让用户更快看到反馈。

### 上传进度

```python
def upload_handler(files, progress=gr.Progress()):
    doc_manager.add_documents(
        files,
        progress_callback=lambda p, desc: progress(p, desc=desc)
    )
```

`gr.Progress` 提供进度条对象。

文档每处理一个文件，`progress_callback` 就把进度转发给界面，显示类似：

```text
正在处理 2/5：manual.pdf
```

### UI 层设计原则

UI 层不做业务逻辑：

- 不直接连接 Qdrant。
- 不直接切块。
- 不直接操作 Agent 图。

它只负责展示、转发和更新界面。

这样分层的好处：

| 好处 | 说明 |
|---|---|
| 易维护 | 界面和业务逻辑解耦 |
| 易测试 | 不打开浏览器也能测试核心模块 |
| 易替换 | 换掉 Gradio 时核心逻辑不用改 |
| 可复用 | 同一套 core 层可以接命令行、Web 或 API |

---

## 阶段 8：RAG 系统总调度与对话接口

### rag_system.py：总装配车间

`RAGSystem` 是所有核心组件的汇聚点。

```python
self.vector_db = VectorDbManager()
self.parent_store = ParentStoreManager()
self.chunker = DocumentChunker()
self.observability = Observability()
self.agent_graph = None
self.thread_id = str(uuid.uuid4())
```

`agent_graph` 延迟到 `initialize()` 里创建，因为构建 Agent 图需要加载模型和工具，开销较大。

### initialize 流程

```python
self.vector_db.create_collection(self.collection_name)
collection = self.vector_db.get_collection(self.collection_name)

self.llm_model_name = self._resolve_ollama_model()
llm = ChatOllama(
    model=self.llm_model_name,
    temperature=config.LLM_TEMPERATURE,
    seed=config.LLM_SEED,
)

tools = ToolFactory(collection).create_tools()
self.agent_graph = create_agent_graph(llm, tools)
```

四步：

1. 创建或校验 Qdrant 集合。
2. 选择本机 Ollama 可用的聊天模型。
3. 基于检索集合创建工具。
4. 用 LLM 和工具编译 Agent 图。

### 模型容错

`_resolve_ollama_model` 的策略：

1. 请求 `config.LLM_MODEL`。
2. 如果本机没有，按备选模型列表找。
3. 备选也没有，就用本机已安装的第一个模型。
4. 完全没有模型时，报错并提示安装方法。

这体现防御性编程：不能假设用户电脑一定装了默认模型。

### thread_id 与对话记忆

```python
self.thread_id = str(uuid.uuid4())
```

每次调用 Agent 图都会带：

```python
{
    "configurable": {"thread_id": self.thread_id},
    "recursion_limit": self.recursion_limit
}
```

`thread_id` 是会话身份：

- 同一个 `thread_id` 共享同一份对话记忆。
- 换新 `thread_id` 相当于失忆。
- 用户清空聊天时，项目会删除旧线程状态并生成新 ID。

### chat_interface.py：对话直播导演

`ChatInterface.chat()` 是生成器，一边监听 Agent 图事件，一边更新界面消息。

```python
for chunk, metadata in self.rag_system.agent_graph.stream(
    stream_input,
    config=config,
    stream_mode="messages"
):
    node = metadata.get("langgraph_node", "")
    ...
    yield response_messages
```

它把不同事件分流到不同处理函数：

| 事件 | 处理函数 | 界面效果 |
|---|---|---|
| 系统节点输出 | `_handle_system_node` | 显示“问题分析”“对话摘要”折叠框 |
| 工具调用请求 | `_handle_tool_call` | 显示“正在调用：检索文档片段” |
| 工具返回结果 | `_handle_tool_result` | 在折叠框中显示结果预览 |
| 最终答案 token | `_handle_llm_token` | 逐字追加到最终回答 |
| 其他内部消息 | 忽略 | 不显示 |

### 界面呈现效果

用户通常会看到：

```text
▸ 🔍 问题分析与改写
▸ 📋 对话历史摘要
▸ 🛠️ 检索文档片段
▸ 🛠️ 读取文档上下文

根据文档，本项目运行 start.bat 即可启动...
```

中间过程收在可折叠消息里，最终答案逐字流式显示。

### 问题澄清的中断与恢复

LangGraph 编译时设置：

```python
interrupt_before=["request_clarification"]
```

如果 `rewrite_query` 判断问题不清楚：

1. 图走到澄清节点前暂停。
2. 界面向用户显示澄清请求。
3. 用户补充信息后再次发送。
4. `chat()` 检测到图处于暂停状态。
5. 把用户补充内容注入当前 State。
6. 图从暂停点继续执行。

### 一次完整对话的生命周期

```text
用户点击发送
→ gradio_app.py 调用 chat_handler
→ chat_interface.py 调用 agent_graph.stream
→ rag_system.py 提供 Agent 图和 thread_id
→ summarize_history 压缩旧对话
→ rewrite_query 改写或澄清
→ agent 子图启动
→ orchestrator 决定调用工具
→ search_child_chunks 混合检索子块
→ retrieve_parent_chunks 读取完整父块
→ should_compress_context 判断是否压缩
→ orchestrator 判断证据是否足够
→ collect_answer 收集答案
→ aggregate_answers 汇总
→ chat_interface 分流事件并 yield
→ Gradio 界面流式更新
```

---

## 完整技术点清单

| 技术 | 项目位置 | 一句话解释 |
|---|---|---|
| RAG | 整体架构 | 先检索证据，再生成答案 |
| Agentic 工作流 | `rag_agent/` | 模型自主判断流程 |
| LangGraph | `graph.py`、`nodes.py`、`edges.py` | 用状态图编排节点 |
| State 管理 | `graph_state.py` | 节点共享状态，合并策略可控 |
| 父子分块 | `document_chunker.py` | 小块检索准，大块读得全 |
| 稠密嵌入 | `Qwen/Qwen3-Embedding-0.6B` | 表达语义相似性 |
| 稀疏嵌入 | `Qdrant/bm25` | 精确匹配关键词和专有名词 |
| 混合检索 | `vector_db_manager.py` | 语义和关键词互补 |
| Qdrant | `db/vector_db_manager.py` | 本地向量数据库 |
| 父块存储 | `db/parent_store_manager.py` | JSON 按 ID 读取完整上下文 |
| 对话记忆 | `summarize_history`、`thread_id` | 旧对话压缩，新会话隔离 |
| 问题澄清 | `rewrite_query`、interrupt | 模糊问题主动询问用户 |
| 上下文压缩 | `compress_context` | 防止检索内容过长 |
| 流式输出 | `yield`、Gradio | 打字机式回答 |
| 分层架构 | `ui/core/db/rag_agent` | 展示、调度、存储、推理解耦 |
| 依赖注入 | `RAGSystem` | 组件统一创建并传递复用 |
| 容错设计 | 模型回退、失败回滚、迭代上限 | 防呆、防死循环、防半成品 |

---

## 学习过程中的关键问答

### RAG 解决什么问题

结论：先检索，再生成，使模型基于真实文档回答，减少编造。

### Agentic RAG 与普通 RAG 的区别

结论：智能体能管理流程，问题不清楚会澄清，检索不足会继续行动，结果不好能基于新证据重新组织答案。

### 为什么要混合检索

结论：

- 稠密检索擅长语义。
- 稀疏检索擅长关键词和稀有专有名词。
- 两者结合，既不漏同义表达，也不漏精确术语。

### 父块为什么用 JSON 而不用 Qdrant

结论：父块只需要按 `parent_id` 精确读取，不需要向量搜索。JSON 文件按路径读取快，结构直观，还能直接用文本编辑器查看。

### `top-k` 是什么

结论：按相似度排序后取前 k 个结果。这个项目取前 7 个，并用相似度阈值 0.4 过滤低质量结果。

### 为什么不能随意增大 `top-k`

结论：取太多会把不相关内容送入上下文，浪费 token，也可能干扰模型判断。

### 冷门专有名词更适合哪种检索

结论：更适合稀疏检索。BM25 对稀有词权重高，冷门词出现时更容易精确命中。

### `thread_id` 的作用

结论：一个 ID 对应一个会话状态。换新 ID 等于清空记忆，新会话没有任何旧上下文。

### 图暂停后如何继续

结论：LangGraph 支持中断恢复。图在澄清节点前暂停，用户补充后，系统把回答注入当前 State，再从暂停点继续。

---

## 后续练习建议

### 练习 1：修改检索配置

修改 `project/config.py`：

- 把 `DEFAULT_RETRIEVAL_K` 从 `7` 改成 `3`，观察证据是否变少。
- 把 `CHILD_CHUNK_SIZE` 从 `500` 改成 `1000`，观察分块效果。

### 练习 2：阅读教学 Notebook

从 `notebooks/` 目录中选择基础示例运行，理解没有 Agent 包装前的朴素 RAG 流程。

### 练习 3：观察 Agent 执行

可以在 `orchestrator` 入口临时添加打印：

```python
print(f"[orchestrator] 收到问题: {state.get('question', '')}")
```

然后启动应用提问，观察终端输出的 Agent 轨迹。

### 练习 4：自测问题

1. 为什么 `rewrite_query` 放在 `summarize_history` 后面？
2. 如果 `MAX_ITERATIONS` 改成 `100`，风险是什么？
3. 换嵌入模型后为什么必须清空索引重建？
4. 如果 UI 层直接操作 Qdrant，会带来哪些问题？
5. `chunk_overlap = 100` 的作用是什么？

### 练习 5：小功能改造

尝试给 Agent 增加一个 `list_documents` 工具：

1. 在 `rag_agent/tools.py` 定义工具。
2. 让工具读取 `parent_store` 中的来源列表。
3. 在提示词或工具描述中说明何时使用。
4. 启动应用测试：“知识库里有哪些文档？”

完成这个小改造后，就从“看懂项目”进入“能修改项目”了。
