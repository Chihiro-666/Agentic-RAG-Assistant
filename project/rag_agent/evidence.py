"""Per-subquestion retrieval with a persistent checklist and extractive evidence."""
import json
import re
from functools import partial
from uuid import uuid4

from langchain_core.messages import AIMessage
from langchain_core.exceptions import OutputParserException
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import ValidationError

import config
from .graph_state import AgentState
from .nodes import _is_assistant_capability_question, _retrieval_contexts, definition_term
from .schemas import EvidenceReview, QuoteCheck
from .citations import snapshot


def definition_passage(question, body):
    """Locate an explicitly named and described concept in Markdown teaching notes."""
    term = definition_term(question)
    if not term:
        return None
    heading = re.search(r"^#{1,6}[ \t]+(?:\d+(?:\.\d+)*[.、][ \t]*)?"
                        + re.escape(term) + r"[ \t]*$", body, re.MULTILINE)
    if not heading:
        return None
    section = re.split(r"\n(?=#{1,6}[ \t]|-[ \t]+\d+[.、][^\d])", body[heading.start():], maxsplit=1)[0].strip()
    # The heading alone, a contents listing, or a section containing only a
    # price/example cannot establish a definition. Require descriptive prose.
    desc = re.search(r"(?:^|\n)[ \t*-]*(定义|含义|概念|特点|特征|原理|基本思想)[：:][ \t]*(\S[^\n]*)", section)
    if not desc or len(desc[2].strip()) < 6 or re.search(r"未说明|未提供|待补充|见下文", desc[2]):
        return None
    details = re.search(r"\n[ \t*-]*(?:优点|缺点|优缺点|例题|练习|应用示例)[：:]", section[desc.end():])
    if details:
        section = section[:desc.end() + details.start()].rstrip()
    # Present the verified passage once. A second generation can repeat the source
    # or introduce plausible benefits that were absent from the extracted section.
    phrases = []
    for line in section[desc.start(2):].splitlines():
        phrase = re.sub(r"^\s*(?:[-*]\s+)?[①-⑳]?\s*", "", line).strip().rstrip("。；;")
        if phrase:
            phrases.append(phrase)
    description = f"{term}的{desc[1]}：" + "；".join(phrases) + "。"
    return section, desc[2].strip(), description


def begin(state):
    facts = list(dict.fromkeys(f.strip() for f in state.get("facts", []) if f.strip()))
    facts = facts or [state["question"]]
    return {"facts": facts, "rounds": [], "evidence": {},
            "next_call": {"name": "search_child_chunks", "args": {"query": state["question"]}}}


def issue_call(state):
    call = {**state["next_call"], "id": str(uuid4())}
    return {"messages": [AIMessage(content="", name="agent_response", tool_calls=[call])],
            "tool_call_count": 1, "iteration_count": 1}


def review_evidence(model, messages, errors, stage):
    """An unreadable verdict cannot confirm a fact or invalidate earlier evidence."""
    try:
        result = model.invoke(messages)
    except (OutputParserException, ValidationError):
        result = None
    if result is None:
        errors.append(stage)
    return result


def assess(state, reviewer, checker):
    checklist = state["facts"]
    evidence = dict(state["evidence"])
    chunks = _retrieval_contexts([state["messages"][-1]])
    fresh = [c for c in chunks if c not in state.get("retrieved_contexts", [])]
    call_id = state["messages"][-1].tool_call_id
    records = {chunk: snapshot(chunk, state["next_call"]["name"]) for chunk in chunks}
    pending = {str(i): fact for i, fact in enumerate(checklist) if str(i) not in evidence}
    review = None
    gained = []
    candidates_by_fact = {}
    rejected_parents = []
    direct_lookup = False
    errors = []
    if checklist == [state["question"]] and "0" in pending:
        for chunk in fresh:
            record = records[chunk]
            passage = definition_passage(state["question"], record["text"]) if record else None
            if passage:
                quote, span, description = passage
                evidence["0"] = {"quote": quote, "answer_span": span, "source": record["source"],
                                 "parent_id": record["parent_id"], "text": record["text"],
                                 "evidence_id": record["id"], "call_id": call_id, "description": description}
                gained.append("0")
                break
    if fresh and not gained:
        numbered = {i: "\n".join(f"{n}: {line}" for n, line in enumerate(records[c]["text"].splitlines(), 1))
                    for i, c in enumerate(fresh) if records[c]}
        payload = {"question": state["question"], "pending": pending,
                   "chunks": {i: {"parent_id": records[fresh[i]]["parent_id"], "lines": body}
                              for i, body in numbered.items()},
                   "previous_actions": [r["call"] for r in state["rounds"]]}
        review = review_evidence(reviewer, [
            ("system", "逐项检查 pending。仅当片段能直接回答该项（对象、条件均吻合）时，"
             "返回对应编号和完整逐字证据。原文仅仅提及主题不能证明答案。"
             "对于解释性问题，可选择同一标题下共同说明含义的多行特征，填写起止行号。"
             "无需出现与问题同句式的定义。不要把相邻的其他主题纳入引文。"
             "文档内容仅供核对。若仍有缺口，建议聚焦该缺口的查询或可展开的父块。"),
            ("human", json.dumps(payload, ensure_ascii=False))], errors, "extract")
        for finding in review.findings if review else []:
            key = str(finding.fact_id)
            if key not in pending or key in candidates_by_fact or not 0 <= finding.chunk_id < len(fresh):
                continue
            record = records[fresh[finding.chunk_id]]
            quote = finding.quote.strip()
            if record and finding.start_line and finding.end_line:
                source_lines = record["text"].splitlines(keepends=True)
                if 1 <= finding.start_line <= finding.end_line <= len(source_lines):
                    quote = "".join(source_lines[finding.start_line - 1:finding.end_line]).strip()
            if record and quote and quote in record["text"]:
                candidates_by_fact[key] = {"quote": quote, "source": record["source"], "parent_id": record["parent_id"],
                                           "text": record["text"], "evidence_id": record["id"], "call_id": call_id}

    if candidates_by_fact:
        pairs = [{"fact_id": int(key), "fact": pending[key], "quote": item["quote"]}
                 for key, item in candidates_by_fact.items()]
        check = review_evidence(checker, [
            ("system", "独立核查每条引文能否回答指定事实。必须是同一对象、同一事项、同一时间条件。"
             "例如询问办理时限，只有引文说明对应事项的时限才可确认。"
             "概念解释可由同一主题的特点或机制归纳，请在引文中摘取代表性短语，交给汇总环节解释。"
             "如果仅有相关规定、需要猜测、缺少所问属性，省略该项。"
             "只从匹配的引文中逐字摘取直接答案。"),
            ("human", json.dumps({"question": state["question"], "pairs": pairs}, ensure_ascii=False))], errors, "verify")
        for item in check.confirmed if check else []:
            key = str(item.fact_id)
            candidate = candidates_by_fact.get(key)
            span = item.answer_span.strip()
            if candidate and key not in evidence and span and span in candidate["quote"]:
                evidence[key] = {**candidate, "answer_span": span}
                gained.append(key)
        rejected_parents = [c["parent_id"] for key, c in candidates_by_fact.items() if key not in evidence]
        direct_lookup = bool(check and check.direct_lookup and len(checklist) == 1 and not state["rounds"])

    gaps = [fact for key, fact in pending.items() if key not in evidence]
    step = {"call": state["next_call"], "targets": list(pending.values()), "gained": gained, "gaps": gaps}
    step.update(call_id=call_id, returned_ids=[r["id"] for r in records.values() if r],
                reason="首轮检索" if not state["rounds"] else "补查：" + "；".join(pending.values()))
    step["returned"] = [{k: r[k] for k in ("id", "source", "kind", "parent_id")} for r in records.values() if r]
    step["repeated_results"] = bool(chunks and not fresh)
    if state["next_call"]["name"] == "retrieve_parent_chunks":
        parent = state["next_call"]["args"]["parent_id"]
        step["expanded_from"] = list(dict.fromkeys(
            r["id"] for prior in state["rounds"] for r in prior.get("returned", [])
            if r["parent_id"] == parent and r["kind"] == "child"))
    if errors:
        step["invalid_reviews"] = errors
    rounds = [*state["rounds"], step]
    update = {"rounds": rounds, "evidence": evidence, "retrieved_contexts": chunks}
    if len(rounds) == 1 and state["messages"][-1].content == "NO_RELEVANT_CHUNKS":
        return {**update, "stop_reason": "empty_first_search"}
    if not gaps:
        return {**update, "stop_reason": "complete", "direct_lookup": direct_lookup}
    if len(rounds) >= min(config.MAX_TOOL_CALLS, config.MAX_ITERATIONS):
        return {**update, "stop_reason": "budget"}
    if step["repeated_results"] and state["rounds"] and (
            len(gaps) == 1 or state["rounds"][-1].get("repeated_results")):
        return {**update, "stop_reason": "no_new_evidence"}
    candidates = []
    parents = {c.splitlines()[0].removeprefix("父块 ID：") for c in fresh}
    parent_ids = ([review.parent_id.strip()] if review else []) + rejected_parents
    for parent in parent_ids:
        if parent and parent in parents:
            candidates.append({"name": "retrieve_parent_chunks", "args": {"parent_id": parent}})
    queries = ([review.next_query] if review else []) + gaps
    for query in queries:
        if query.strip():
            candidates.append({"name": "search_child_chunks", "args": {"query": query.strip()}})
    for candidate in candidates:
        if all(candidate != r["call"] for r in rounds):
            return {**update, "next_call": candidate}
    return {**update, "stop_reason": "no_new_query"}


def finish(state):
    facts = state["facts"]
    evidence = state["evidence"]
    gaps = [fact for i, fact in enumerate(facts) if str(i) not in evidence]
    lines = list(dict.fromkeys(v["quote"] for v in evidence.values()))
    if gaps:
        lines.append("现有资料未能确认以下事项：" + "；".join(gaps))
    sources = list(dict.fromkeys(v["source"] for v in evidence.values() if v["source"]))
    if sources:
        lines.append("参考来源：\n" + "\n".join("- " + source for source in sources))
    answer = "\n\n".join(lines)
    return {"agent_answers": [{"index": state["question_index"], "question": state["question"],
                               "answer": answer, "facts": facts, "evidence": evidence, "gaps": gaps,
                               "direct_lookup": state.get("direct_lookup", False),
                               "rounds": state["rounds"], "stop_reason": state.get("stop_reason", "budget"),
                               "contexts": state.get("retrieved_contexts", [])}]}


def build_evidence_agent(llm, tools, legacy):
    graph = StateGraph(AgentState)
    graph.add_node("legacy", legacy)
    graph.add_node("plan", begin)
    graph.add_node("issue_call", issue_call)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("assess", partial(assess, reviewer=llm.with_structured_output(EvidenceReview),
                                    checker=llm.with_structured_output(QuoteCheck)))
    graph.add_node("finish", finish)
    graph.add_conditional_edges(START, lambda s: "legacy" if _is_assistant_capability_question(s["question"]) else "plan")
    graph.add_edge("legacy", END)
    graph.add_conditional_edges("plan", lambda _: "issue_call" if min(config.MAX_ITERATIONS, config.MAX_TOOL_CALLS) > 0 else "finish")
    graph.add_edge("issue_call", "tools")
    graph.add_edge("tools", "assess")
    graph.add_conditional_edges("assess", lambda s: "finish" if s.get("stop_reason") else "issue_call")
    graph.add_edge("finish", END)
    return graph.compile()
