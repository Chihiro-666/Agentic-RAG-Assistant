import json
import re
from html import escape
from rag_agent.citations import MARKER
from langchain_core.messages import HumanMessage, AIMessageChunk, ToolMessage
from core.execution_logger import log_chat_end, log_chat_start, log_error


"""
 Gradio 聊天界面和 LangGraph 对话工作流之间的适配层。
它接收用户的问题，交给 RAG Agent 处理，
再把 Agent 运行中的信息——例如问题分析、工具调用、检索结果和最终回答——整理成 Gradio 能显示的消息，并逐步返回。
可以把它理解成“聊天流程的翻译员”：一边读懂 Agent 发出的事件，一边把它们转换为用户在聊天窗口里看到的内容。
"""

SYSTEM_NODES = {"summarize_history", "rewrite_query"}
FINAL_RESPONSE_NODES = {"aggregate_answers"}
TOOL_DISPLAY_NAMES = {
    "search_child_chunks": "\u68c0\u7d22\u6587\u6863\u7247\u6bb5",
    "retrieve_parent_chunks": "\u8bfb\u53d6\u6587\u6863\u4e0a\u4e0b\u6587",
}
TOOL_RESULT_MESSAGES = {
    "NO_RELEVANT_CHUNKS": "未在知识库中找到相关文档片段。",
    "NO_PARENT_DOCUMENT": "未找到对应的完整文档内容。",
}

# --- Helpers ---

def make_message(content, *, title=None, node=None):
    msg = {"role": "assistant", "content": content}
    if title or node:
        msg["metadata"] = {k: v for k, v in {"title": title, "node": node}.items() if v}
    return msg


def find_msg_idx(messages, node):
    return next(
        (i for i, m in enumerate(messages) if m.get("metadata", {}).get("node") == node),
        None,
    )


def parse_rewrite_json(buffer):
    match = re.search(r"\{.*\}", buffer, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except Exception:
        return None


# --- End of Helpers ---

def render_citations(message):
    trace = message.additional_kwargs.get("trace")
    if not trace:
        return message.content
    if trace["subquestions"] and all(s["stop_reason"] == "empty_first_search" for s in trace["subquestions"]):
        return message.content
    catalog = message.additional_kwargs.get("citations", {})
    calls = {step["call_id"]: step["call"] for sub in trace["subquestions"] for step in sub["rounds"]}
    rendered = []
    for line in message.content.splitlines():
        refs = list(dict.fromkeys(MARKER.findall(line)))
        rendered.append(MARKER.sub("", line).rstrip())
        for ref in refs:
            if ref not in catalog:
                continue
            entry = catalog[ref]
            locations = []
            for origin in entry["origins"]:
                call = calls[origin["call_id"]]
                params = json.dumps(call["args"], ensure_ascii=False)
                locations.append(f"{origin['question']}\n引文：{origin['quote']}\n"
                                 f"{call['name']} {params}\n调用 {origin['call_id']}")
            origins = "\n\n".join(locations)
            # Keep Markdown processing outside the snapshot, including its blank lines.
            original = escape(entry["text"]).replace("\n", "&#10;")
            rendered.append(f"<details><summary>查看原文 · {escape(entry['source'])} · {ref}</summary>"
                            f"<pre>{original}</pre><p>引用位置与工具调用</p><pre>{escape(origins)}</pre></details>")
    events = []
    for sub in trace["subquestions"]:
        events.append(sub["question"])
        for step in sub["rounds"]:
            params = json.dumps(step["call"]["args"], ensure_ascii=False)
            events.append(f"{step['reason']} · {step['call']['name']} {params}\n"
                          f"调用 {step['call_id']} → {', '.join(step['returned_ids']) or '无证据'}")
            if step.get("expanded_from"):
                events.append("展开自 " + ", ".join(step["expanded_from"]))
        events.append(f"停止条件：{sub['stop_reason']}\n")
    rendered.append(f"<details><summary>执行记录 · {escape(trace['request_id'])}</summary>"
                    f"<pre>{escape(chr(10).join(events))}</pre></details>")
    return "\n\n".join(rendered)

class ChatInterface:

    def __init__(self, rag_system):
        self.rag_system = rag_system

    def _handle_system_node(self, chunk, node, response_messages, system_node_buffer):
        """Keep internal analysis hidden while displaying any needed clarification."""
        if node != "rewrite_query":
            return

        system_node_buffer[node] = system_node_buffer.get(node, "") + chunk.content
        self._surface_clarification(system_node_buffer[node], response_messages)

    def _surface_clarification(self, buffer, response_messages):
        """If the query is unclear, add/update a plain clarification message."""
        data          = parse_rewrite_json(buffer) or {}
        clarification = data.get("clarification_needed", "")
        if not data.get("is_clear") and clarification.strip().lower() not in ("", "no"):
            cidx = find_msg_idx(response_messages, "clarification")
            if cidx is None:
                response_messages.append(make_message(clarification, node="clarification"))
            else:
                response_messages[cidx]["content"] = clarification

    def _handle_tool_call(self, chunk, response_messages, active_tool_calls):
        """Register new tool calls as collapsible messages."""
        for tc in chunk.tool_calls:
            if tc.get("id") and tc["id"] not in active_tool_calls:
                display_name = TOOL_DISPLAY_NAMES.get(tc["name"], tc["name"])
                response_messages.append(
                    make_message(f"\u6b63\u5728\u8c03\u7528\uff1a`{display_name}`...", title=f"\U0001F6E0\ufe0f {display_name}")
                )
                active_tool_calls[tc["id"]] = len(response_messages) - 1

    def _handle_tool_result(self, chunk, response_messages, active_tool_calls):
        """Fill in the tool result inside the matching collapsible message."""
        idx = active_tool_calls.get(chunk.tool_call_id)
        if idx is not None:
            content = str(chunk.content)
            preview = TOOL_RESULT_MESSAGES.get(content)
            if preview is None and content.startswith("PARENT_RETRIEVAL_ERROR:"):
                preview = "完整文档内容读取失败：" + content.partition(":")[2].strip()
            elif preview is None and content.startswith("RETRIEVAL_ERROR:"):
                preview = "文档片段检索失败：" + content.partition(":")[2].strip()
            elif preview is None:
                preview = content
            preview = preview[:300]
            suffix  = "\n..." if len(preview) == 300 and len(content) > 300 else ""
            response_messages[idx]["content"] = f"```\n{preview}{suffix}\n```"

    def _handle_llm_token(self, chunk, node, response_messages):
        """Append streaming LLM tokens to the last plain assistant message."""
        last = response_messages[-1] if response_messages else None
        if not (last and last.get("role") == "assistant" and "metadata" not in last):
            response_messages.append(make_message(""))
        response_messages[-1]["content"] += chunk.content

    def chat(self, message, history, session_id=None):
        """Generator that streams Gradio chat message dicts."""
        if not self.rag_system.agent_graph:
            yield "⚠️ 系统尚未初始化。"
            return

        config        = self.rag_system.get_config(session_id)
        current_state = self.rag_system.agent_graph.get_state(config)
        log_chat_start(message.strip(), config["configurable"]["thread_id"], bool(current_state.next))

        try:
            if current_state.next:
                self.rag_system.agent_graph.update_state(config, {"messages": [HumanMessage(content=message.strip())]})
                stream_input = None
            else:
                stream_input = {"messages": [HumanMessage(content=message.strip())]}

            response_messages  = []
            active_tool_calls  = {}
            system_node_buffer = {}

            for chunk, metadata in self.rag_system.agent_graph.stream(stream_input, config=config, stream_mode="messages"):
                node = metadata.get("langgraph_node", "")

                if node in SYSTEM_NODES and isinstance(chunk, AIMessageChunk) and chunk.content:
                    self._handle_system_node(chunk, node, response_messages, system_node_buffer)

                elif hasattr(chunk, "tool_calls") and chunk.tool_calls:
                    self._handle_tool_call(chunk, response_messages, active_tool_calls)

                elif isinstance(chunk, ToolMessage):
                    self._handle_tool_result(chunk, response_messages, active_tool_calls)

                elif isinstance(chunk, AIMessageChunk) and chunk.content and node in FINAL_RESPONSE_NODES:
                    self._handle_llm_token(chunk, node, response_messages)

                else:
                    continue

                yield response_messages

            final_state = self.rag_system.agent_graph.get_state(config)
            if not final_state.next and final_state.values.get("messages"):
                final_message = final_state.values["messages"][-1]
                final_text = render_citations(final_message)
                if final_message.additional_kwargs.get("trace"):
                    # The completed answer already has an expandable execution log.
                    response_messages = []
                if not response_messages or "metadata" in response_messages[-1]:
                    response_messages.append(make_message(final_text))
                else:
                    response_messages[-1]["content"] = final_text
                yield response_messages
            log_chat_end(getattr(final_state, "values", final_state))

        except Exception as e:
            log_error("chat", e)
            yield f"❌ 发生错误：{str(e)}"

    def clear_session(self, session_id=None):
        self.rag_system.reset_thread(session_id)
        self.rag_system.observability.flush()
