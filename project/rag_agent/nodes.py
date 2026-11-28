import re
from uuid import uuid4
from langgraph.config import get_config
from typing import Literal, Set
from langchain_core.messages import SystemMessage, HumanMessage, RemoveMessage, AIMessage, ToolMessage
from langgraph.types import Command
from .graph_state import State, AgentState
from .schemas import QueryAnalysis, ResearchPlan
from .citations import MARKER, citation_catalog, related_passages
from core.execution_logger import log_evidence_trace
from .prompts import *
from utils import estimate_context_tokens
from config import BASE_TOKEN_THRESHOLD, CHILD_CHUNK_SEPARATOR, MAIN_HISTORY_MESSAGES_TO_KEEP, TOKEN_GROWTH_FACTOR

if MAIN_HISTORY_MESSAGES_TO_KEEP < 2:
    raise ValueError("MAIN_HISTORY_MESSAGES_TO_KEEP 必须至少为 2。")

PRE_ANSWER_HISTORY_MESSAGES_TO_KEEP = max(MAIN_HISTORY_MESSAGES_TO_KEEP - 1, 0)


def definition_term(question):
    """Recognize a standalone, explicitly named Chinese definition question."""
    match = re.fullmatch(r"(?:请问)?(?:什么是([\w +#.-]{1,40})|([\w +#.-]{1,40})是什么)[？?]?", question.strip())
    if not match or re.search(r"以及|并且|分别|还有|区别|它|上述|这个|那个", question):
        return None
    return (match.group(1) or match.group(2)).strip()


def _is_assistant_capability_question(query: str) -> bool:
    normalized_query = re.sub(r"\s+", "", query)
    capability_phrases = (
        "你能做什么",
        "你可以做什么",
        "你能够做什么",
        "能做些什么",
        "可以做些什么",
        "能提供什么功能",
        "你能帮我做什么",
        "你可以帮我做什么",
    )
    return any(phrase in normalized_query for phrase in capability_phrases)


def _is_plain_conversation_message(msg) -> bool:
    return (
        isinstance(msg, (HumanMessage, AIMessage))
        and not getattr(msg, "tool_calls", None)
        and not getattr(msg, "name", None)
    )

def _name_internal_message(message, name):
    """Tag a subgraph-only message so it is not treated as chat history."""
    return message.model_copy(update={"name": name})

def _retrieval_contexts(messages) -> list[str]:
    contexts = []
    ignored_prefixes = (
        "NO_RELEVANT_CHUNKS",
        "NO_PARENT_DOCUMENT",
        "RETRIEVAL_ERROR:",
        "PARENT_RETRIEVAL_ERROR:",
    )
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        content = str(message.content).strip()
        if content and not content.startswith(ignored_prefixes):
            parts = content.split(CHILD_CHUNK_SEPARATOR) if message.name == "search_child_chunks" else [content]
            contexts.extend(part for part in parts if part)
    return list(dict.fromkeys(contexts))

def _format_conversation(messages) -> str:
    lines = []
    for msg in messages:
        role = "用户" if isinstance(msg, HumanMessage) else "助手"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)

def _remove_messages_not_in(messages, keep_ids):
    removals = []
    for msg in messages:
        msg_id = getattr(msg, "id", None)
        if isinstance(msg, SystemMessage) or not msg_id:
            continue
        if msg_id not in keep_ids:
            removals.append(RemoveMessage(id=msg_id))
    return removals

def _recent_conversation(messages, pending_query="") -> list:
    """Return recent context before the current user message.

    During clarification, exclude the unresolved query and the assistant's
    clarification request because they are represented explicitly.
    """
    plain_messages = [msg for msg in messages if _is_plain_conversation_message(msg)]
    recent_messages = plain_messages[:-1]

    if pending_query:
        for index in range(len(recent_messages) - 1, -1, -1):
            msg = recent_messages[index]
            if isinstance(msg, HumanMessage) and str(msg.content).strip() == pending_query:
                return recent_messages[:index]

    return recent_messages

def summarize_history(state: State, llm):
    messages = state.get("messages", [])
    updates = {"agent_answers": [{"__reset__": True}]}

    if not messages:
        return updates

    plain_messages = [msg for msg in messages if _is_plain_conversation_message(msg)]
    keep_count = PRE_ANSWER_HISTORY_MESSAGES_TO_KEEP
    messages_to_summarize = plain_messages[:-keep_count] if len(plain_messages) > keep_count else []
    keep_ids = {getattr(msg, "id", None) for msg in plain_messages[-keep_count:]}
    keep_ids.discard(None)

    removals = _remove_messages_not_in(messages, keep_ids)
    if removals:
        updates["messages"] = removals

    if not messages_to_summarize:
        return updates

    existing_summary = state.get("conversation_summary", "").strip()
    conversation = "已有摘要：\n"
    conversation += f"{existing_summary or '(none)'}\n\n"
    conversation += "需要合并到摘要中的新消息：\n"
    conversation += _format_conversation(messages_to_summarize)

    summary_response = llm.invoke([
        SystemMessage(content=get_conversation_summary_prompt()),
        HumanMessage(content=conversation),
    ])
    updates["conversation_summary"] = summary_response.content.strip()
    return updates

def rewrite_query(state: State, llm, plan_facts=False):
    last_message = state["messages"][-1]
    current_query = str(last_message.content).strip()
    conversation_summary = state.get("conversation_summary", "").strip()
    pending_query = state.get("pendingQuery", "").strip()
    pending_clarifications = state.get("pendingClarifications", [])
    recent_messages = _recent_conversation(state["messages"], pending_query)

    if not pending_query and _is_assistant_capability_question(current_query):
        return {
            "questionIsClear": True,
            "originalQuery": current_query,
            "pendingQuery": "",
            "pendingClarifications": [],
            "rewrittenQuestions": [current_query],
            "fact_plans": [],
        }

    context_parts = []
    if conversation_summary:
        context_parts.append(f"对话摘要：\n{conversation_summary}")
    if recent_messages:
        context_parts.append(f"近期对话：\n{_format_conversation(recent_messages)}")

    if pending_query:
        clarifications = [*pending_clarifications, current_query]
        clarification_text = "\n".join(
            f"{index}. {value}" for index, value in enumerate(clarifications, start=1)
        )
        context_parts.append(
            f"尚未解决的用户问题：\n{pending_query}\n\n"
            f"用户补充信息：\n{clarification_text}"
        )
        original_query = f"{pending_query}\nClarifications:\n{clarification_text}"
    else:
        clarifications = []
        context_parts.append(f"用户问题：\n{current_query}")
        original_query = current_query

    context_section = "\n\n".join(context_parts)
    llm_with_structure = llm.with_structured_output(ResearchPlan if plan_facts else QueryAnalysis)
    prompt = get_rewrite_query_prompt()
    if plan_facts:
        prompt += ("\n待查项用中性问题或属性名称描述，只覆盖用户要求。"
                   "概念解释只需核实概念的含义或关键特征，不预设定义、阶段、数量或结论。")
    response = llm_with_structure.invoke([SystemMessage(content=prompt), HumanMessage(content=context_section)])
    clarification_message_update = (
        [_name_internal_message(last_message, "clarification_response")]
        if pending_query else []
    )

    if response.questions and response.is_clear:
        questions = [q.question for q in response.questions] if plan_facts else response.questions
        facts = [q.facts for q in response.questions] if plan_facts else []
        # Keep an explicitly named standalone definition as an open question.
        # Resolve contextual follow-ups using the normal history-aware planner.
        independent = (not recent_messages and not conversation_summary) or questions == [current_query]
        if plan_facts and not pending_query and independent and definition_term(current_query):
            questions, facts = [current_query], [[current_query]]
        return {
            "questionIsClear": True,
            "originalQuery": original_query,
            "pendingQuery": "",
            "pendingClarifications": [],
            "rewrittenQuestions": questions,
            "fact_plans": facts,
            "messages": clarification_message_update,
        }

    clarification = response.clarification_needed if response.clarification_needed and len(response.clarification_needed.strip()) > 10 else "我还需要更多信息才能理解你的问题。"
    return {
        "questionIsClear": False,
        "originalQuery": "",
        "pendingQuery": pending_query or current_query,
        "pendingClarifications": clarifications,
        "rewrittenQuestions": [],
        "messages": clarification_message_update + [
            AIMessage(content=clarification, name="clarification")
        ],
    }

def request_clarification(state: State):
    return {}

# --- Agent Nodes ---
def orchestrator(state: AgentState, llm_with_tools):
    context_summary = state.get("context_summary", "").strip()
    sys_msg = SystemMessage(content=get_orchestrator_prompt())
    summary_injection = (
        [HumanMessage(content=f"[前序检索的压缩上下文]\n\n{context_summary}")]
        if context_summary else []
    )
    if not state.get("messages"):
        human_msg = HumanMessage(content=state["question"], name="agent_question")
        messages = [sys_msg] + summary_injection + [human_msg]
        if not _is_assistant_capability_question(str(state["question"])):
            force_search = HumanMessage(content="回答此问题前，必须首先调用 'search_child_chunks' 检索文档。")
            messages.append(force_search)
        response = llm_with_tools.invoke(messages)
        response = _name_internal_message(response, "agent_response")
        return {"messages": [human_msg, response], "tool_call_count": len(response.tool_calls or []), "iteration_count": 1}

    response = llm_with_tools.invoke([sys_msg] + summary_injection + state["messages"])
    response = _name_internal_message(response, "agent_response")
    tool_calls = response.tool_calls if hasattr(response, "tool_calls") else []
    return {"messages": [response], "tool_call_count": len(tool_calls) if tool_calls else 0, "iteration_count": 1}

def fallback_response(state: AgentState, llm):
    seen = set()
    unique_contents = []
    for m in state["messages"]:
        if isinstance(m, ToolMessage) and m.content not in seen:
            unique_contents.append(m.content)
            seen.add(m.content)

    context_summary = state.get("context_summary", "").strip()

    context_parts = []
    if context_summary:
        context_parts.append(f"## 前序检索的压缩上下文\n\n{context_summary}")
    if unique_contents:
        context_parts.append(
            "## 当前检索数据\n\n" +
            "\n\n".join(f"--- 数据来源 {i} ---\n{content}" for i, content in enumerate(unique_contents, 1))
        )

    context_text = "\n\n".join(context_parts) if context_parts else "未从文档中检索到数据。"

    prompt_content = (
        f"用户问题：{state.get('question')}\n\n"
        f"{context_text}\n\n"
        f"指令：\n用简体中文，仅根据以上数据尽可能准确地回答用户问题。必要时保留原文中的专有名称、引文和技术术语。"
    )
    response = llm.invoke([SystemMessage(content=get_fallback_response_prompt()), HumanMessage(content=prompt_content)])
    response = _name_internal_message(response, "agent_response")
    return {"messages": [response]}

def should_compress_context(state: AgentState) -> Command[Literal["compress_context", "orchestrator"]]:
    messages = state["messages"]

    new_ids: Set[str] = set()
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                if tc["name"] == "retrieve_parent_chunks":
                    raw = tc["args"].get("parent_id") or tc["args"].get("id") or tc["args"].get("ids") or []
                    if isinstance(raw, str):
                        new_ids.add(f"parent::{raw}")
                    else:
                        new_ids.update(f"parent::{r}" for r in raw)

                elif tc["name"] == "search_child_chunks":
                    query = tc["args"].get("query", "")
                    if query:
                        new_ids.add(f"search::{query}")
            break

    updated_ids = state.get("retrieval_keys", set()) | new_ids

    current_token_messages = estimate_context_tokens(messages)
    current_token_summary = estimate_context_tokens([HumanMessage(content=state.get("context_summary", ""))])
    current_tokens = current_token_messages + current_token_summary

    max_allowed = BASE_TOKEN_THRESHOLD + int(current_token_summary * TOKEN_GROWTH_FACTOR)

    goto = "compress_context" if current_tokens > max_allowed else "orchestrator"
    return Command(
        update={
            "retrieval_keys": updated_ids,
            "retrieved_contexts": _retrieval_contexts(messages),
        },
        goto=goto,
    )

def compress_context(state: AgentState, llm):
    messages = state["messages"]
    existing_summary = state.get("context_summary", "").strip()

    if not messages:
        return {}

    conversation_text = f"用户问题：\n{state.get('question')}\n\n需要压缩的对话：\n\n"
    if existing_summary:
        conversation_text += f"[前序压缩上下文]\n{existing_summary}\n\n"

    for msg in messages[1:]:
        if isinstance(msg, AIMessage):
            tool_calls_info = ""
            if getattr(msg, "tool_calls", None):
                calls = ", ".join(f"{tc['name']}({tc['args']})" for tc in msg.tool_calls)
                tool_calls_info = f" | 工具调用：{calls}"
            conversation_text += f"[助手{tool_calls_info}]\n{msg.content or '（仅调用工具）'}\n\n"
        elif isinstance(msg, ToolMessage):
            tool_name = getattr(msg, "name", "tool")
            conversation_text += f"[工具结果 — {tool_name}]\n{msg.content}\n\n"

    summary_response = llm.invoke([SystemMessage(content=get_context_compression_prompt()), HumanMessage(content=conversation_text)])
    new_summary = summary_response.content

    retrieved_ids: Set[str] = state.get("retrieval_keys", set())
    if retrieved_ids:
        parent_ids = sorted(r for r in retrieved_ids if r.startswith("parent::"))
        search_queries = sorted(r.replace("search::", "") for r in retrieved_ids if r.startswith("search::"))

        block = "\n\n---\n**已执行的检索（不要重复）：**\n"
        if parent_ids:
            block += "已读取的父块：\n" + "\n".join(f"- {p.replace('parent::', '')}" for p in parent_ids) + "\n"
        if search_queries:
            block += "已执行的搜索查询：\n" + "\n".join(f"- {q}" for q in search_queries) + "\n"
        new_summary += block

    # Keep immutable tool snapshots outside the lossy model summary.
    contexts = list(dict.fromkeys([*state.get("retrieved_contexts", []), *_retrieval_contexts(messages)]))
    headers = [chunk.partition("\n内容：")[0] for chunk in contexts]
    if headers:
        new_summary += "\n\n已检索证据索引：\n" + "\n".join(headers)
    return {"context_summary": new_summary, "retrieved_contexts": contexts,
            "messages": [RemoveMessage(id=m.id) for m in messages[1:]]}

def collect_answer(state: AgentState):
    last_message = state["messages"][-1]
    is_valid = isinstance(last_message, AIMessage) and last_message.content and not last_message.tool_calls
    answer = last_message.content if is_valid else "暂时无法生成回答。"
    return {
        "final_answer": answer,
        "agent_answers": [{
            "index": state["question_index"],
            "question": state["question"],
            "answer": answer,
            "contexts": state.get("retrieved_contexts", []),
        }]
    }
# --- End of Agent Nodes---

def cited_answer(question, answers, llm):
    catalog = citation_catalog(answers)
    lines = list(dict.fromkeys(f"{origin['quote']} [{ref}]"
                               for ref, entry in catalog.items() for origin in entry["origins"]))
    missing_questions = list(dict.fromkeys(
        gap if gap in question else ans["question"].strip().rstrip("。？！?；; ")
        for ans in answers for gap in ans["gaps"] if gap))
    direct = len(answers) == 1 and answers[0].get("direct_lookup") and "什么是" not in question and "是什么" not in question
    section_answer = None
    if len(answers) == 1 and len(catalog) == 1 and not missing_questions:
        section_answer = answers[0]["evidence"].get("0", {}).get("description")
    if section_answer:
        lines = [f"{section_answer} [{next(iter(catalog))}]"]
    elif lines and not direct:
        prompt = get_aggregation_prompt() + "\n仅根据已核实引文作答。文件名与未确认事项由程序另外展示。"
        single_source = len(catalog) == 1 and not missing_questions
        if single_source:
            prompt = ("只依据引文，用简体中文直接回答用户。概念解释用两三句话概括含义和核心特征。"
                      "只回答用户所问。输出一个正文段落。来源和引用由程序附上。")
            material = "\n".join(dict.fromkeys(o["quote"] for o in next(iter(catalog.values()))["origins"]))
        else:
            prompt += "\n每行一个结论，行末复制支持该结论的 [E-…] 标记，覆盖所有给出的证据。"
            material = "\n".join(lines)
        response = llm.invoke([SystemMessage(content=prompt),
                               HumanMessage(content=question + "\n\n已核实引文：\n" + material)],
                              config={"tags": ["nostream"]})
        draft = [s.strip() for s in response.content.splitlines() if s.strip()]
        if single_source and draft and "[E-" not in response.content:
            ref = next(iter(catalog))
            draft = ["\n".join(draft) + f" [{ref}]"]
        used = set(MARKER.findall("\n".join(draft)))
        if used == set(catalog) and draft and all(MARKER.search(s) and MARKER.sub("", s).strip()
                                                   and "[E-" not in MARKER.sub("", s) for s in draft):
            lines = draft
    if all(ans["stop_reason"] == "empty_first_search" for ans in answers):
        lines = ["本次检索未能核实，首轮检索未找到相关内容。"]
    elif missing_questions:
        lines.append("本次检索未能找到足够依据回答这个问题。" if not lines and len(answers) == 1 else
                     "本次检索尚未核实：" + "；".join(missing_questions) + "。")
        background = []
        for ans in answers:
            if not ans["gaps"]:
                continue
            for record, quote, call_id in related_passages(ans):
                ref = record["id"]
                entry = catalog.setdefault(ref, {"source": record["source"], "parent_id": record["parent_id"],
                                                 "text": record["text"], "origins": []})
                entry["origins"].append({"call_id": call_id, "question": ans["question"],
                                         "role": "background", "quote": quote})
                preview = " ".join(quote.split())
                background.append(f"> {preview} [{ref}]")
        if background:
            lines.append("**本次检索到的相关原文（供参考）**")
            lines.extend(dict.fromkeys(background))
        else:
            lines.append("没有找到可补充展示的相关原文。")
    request_id = get_config().get("metadata", {}).get("request_id") or uuid4().hex
    trace = {"request_id": request_id, "question": question,
             "subquestions": [{"question": a["question"], "rounds": a["rounds"],
                               "stop_reason": a["stop_reason"]} for a in answers]}
    log_evidence_trace(trace)
    return AIMessage(content="\n\n".join(lines), additional_kwargs={"citations": catalog, "trace": trace})


def aggregate_answers(state: State, llm):
    messages = state.get("messages", [])
    plain_messages = [msg for msg in messages if _is_plain_conversation_message(msg)]
    keep_ids = {getattr(msg, "id", None) for msg in plain_messages[-PRE_ANSWER_HISTORY_MESSAGES_TO_KEEP:]}
    keep_ids.discard(None)
    removals = _remove_messages_not_in(messages, keep_ids)

    if not state.get("agent_answers"):
        return {"messages": removals + [AIMessage(content="暂时没有生成答案。")]}

    sorted_answers = sorted(state["agent_answers"], key=lambda x: x["index"])
    tracked = [a for a in sorted_answers if "rounds" in a
               and all("evidence_id" in v for v in a.get("evidence", {}).values())
               and all("call_id" in r for r in a["rounds"])]
    if tracked:
        message = cited_answer(state["originalQuery"], tracked, llm)
        other_answers = [a["answer"] for a in sorted_answers if a not in tracked]
        if other_answers:
            message.content = "\n\n".join([message.content, *other_answers])
        return {"messages": removals + [message]}
    direct = len(sorted_answers) == 1 and sorted_answers[0].get("direct_lookup")
    has_gaps = any(ans.get("gaps") for ans in sorted_answers)
    if direct and not has_gaps:
        answer = "\n\n".join(ans["answer"] for ans in sorted_answers)
        return {"messages": removals + [AIMessage(content=answer)]}

    if has_gaps:
        formatted_answers = []
        for i, ans in enumerate(sorted_answers, start=1):
            section = [f"检索问题 {i}：{ans['question']}", "已核实的证据："]
            verified = ans.get("evidence", {})
            if verified:
                for item in verified.values():
                    citation = f"（来源：{item['source']}）" if item.get("source") else ""
                    section.append(f"- {item['quote']}{citation}")
            else:
                section.append("- 没有取得可确认的直接证据。")
            gaps = ans.get("gaps", [])
            if gaps:
                section.append("未核实的待查项（不是已确认的事实）：")
                section.extend(f"- {gap}" for gap in gaps)
            formatted_answers.append("\n".join(section))

        user_message = HumanMessage(content=(
            f"用户原始问题：{state['originalQuery']}\n\n"
            + "\n\n".join(formatted_answers)
        ))
        synthesis_response = llm.invoke([
            SystemMessage(content=get_aggregation_prompt()),
            user_message,
        ])
        return {"messages": removals + [AIMessage(content=synthesis_response.content)]}

    formatted_answers = ""
    for i, ans in enumerate(sorted_answers, start=1):
        formatted_answers += (f"\n检索回答 {i}：\n"f"{ans['answer']}\n")

    user_message = HumanMessage(content=f"""用户原始问题：{state["originalQuery"]}\n检索到的回答：{formatted_answers}""")
    synthesis_response = llm.invoke([SystemMessage(content=get_aggregation_prompt()), user_message])
    return {"messages": removals + [AIMessage(content=synthesis_response.content)]}
