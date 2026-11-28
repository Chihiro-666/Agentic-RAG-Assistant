"""Exercise the actual LangGraph subgraph with controlled retrieval and reviews."""
import sys
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project"))
from langchain_core.runnables import RunnableLambda
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

import config
from rag_agent.evidence import build_evidence_agent, definition_passage
from rag_agent.graph import create_agent_graph
from rag_agent.nodes import aggregate_answers, compress_context, rewrite_query
from rag_agent.citations import format_chunk, snapshot, MARKER
from rag_agent.schemas import ConfirmedFact, EvidenceReview, Finding, QuoteCheck, ResearchPlan, ResearchQuestion
from core.chat_interface import ChatInterface


def review(*findings, query="", parent=""):
    return EvidenceReview(findings=[Finding(fact_id=i, chunk_id=0, quote=q) for i, q in findings],
                          next_query=query, parent_id=parent)


def confirm_quotes(messages):
    pairs = json.loads(messages[-1][1])["pairs"]
    return QuoteCheck(direct_lookup=True, confirmed=[ConfirmedFact(fact_id=p["fact_id"], answer_span=p["quote"]) for p in pairs
                                if p["quote"] != "非本事项。"])


class EvidenceLoopTest(unittest.TestCase):
    def run_unverified_chat(self, outputs):
        calls = []
        question = "申请的办理期限是多久？"

        @tool
        def search_child_chunks(query: str) -> str:
            """Return the next controlled retrieval result."""
            calls.append(query)
            return outputs[len(calls) - 1]

        planner = Mock()
        planner.invoke.return_value = ResearchPlan(is_clear=True, clarification_needed="", questions=[
            ResearchQuestion(question=question, facts=["办理期限"])])
        reviewer = Mock()
        reviewer.invoke.return_value = review(query="办理时限规定")
        llm = Mock()
        llm.with_structured_output.side_effect = {ResearchPlan: planner, EvidenceReview: reviewer,
                                                 QuoteCheck: Mock()}.__getitem__
        system = Mock()
        system.agent_graph = create_agent_graph(llm, [search_child_chunks])
        cfg = {"configurable": {"thread_id": "unverified"}}
        system.get_config.return_value = cfg
        with patch.object(config, "MAX_TOOL_CALLS", 2):
            rendered = list(ChatInterface(system).chat(question, []))[-1][-1]["content"]
        msg = system.agent_graph.get_state(cfg).values["messages"][-1]
        return calls, rendered, msg

    def test_first_search_empty_stops_and_gives_plain_notice(self):
        calls, rendered, msg = self.run_unverified_chat(["NO_RELEVANT_CHUNKS"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(rendered, "本次检索未能核实，首轮检索未找到相关内容。")
        self.assertEqual(msg.additional_kwargs["trace"]["subquestions"][0]["stop_reason"], "empty_first_search")

    def test_later_empty_search_preserves_semantic_hit_from_first_call(self):
        passage = "材料齐备后由柜台受理。"
        calls, rendered, msg = self.run_unverified_chat([
            format_chunk("child", "手册.md", "p1", passage), "NO_RELEVANT_CHUNKS"])
        self.assertEqual(len(calls), 2)
        self.assertLess(rendered.index("足够依据"), rendered.index(passage))
        ref, = MARKER.findall(msg.content)
        origin, = msg.additional_kwargs["citations"][ref]["origins"]
        rounds = msg.additional_kwargs["trace"]["subquestions"][0]["rounds"]
        self.assertEqual(origin["role"], "background")
        self.assertEqual(origin["call_id"], rounds[0]["call_id"])
        self.assertFalse(rounds[1]["returned_ids"])

    def test_concept_section_ends_before_next_topic(self):
        body = ("# 3.瀑布模型  \n特点：软件开发过程与软件生命周期一致。\n- 线性模型，没有反馈。"
                "\n优点：简单易懂。\n# 4.螺旋模型\n特点：引入风险分析。")
        quote, _, description = definition_passage("什么是瀑布模型？", body)
        self.assertEqual(description, "瀑布模型的特点：软件开发过程与软件生命周期一致；线性模型，没有反馈。")
        self.assertIn("线性模型", quote)
        self.assertNotIn("风险分析", quote)
        self.assertNotIn("优点", quote)
        self.assertIsNone(definition_passage("什么是迭代模型？", body))
        self.assertIsNone(definition_passage("什么是瀑布模型？", "# 瀑布模型\n# 螺旋模型\n特点：引入风险分析。"))
        self.assertIsNone(definition_passage("瀑布模型的提出者是谁？", body))

    def test_definition_does_not_inherit_planner_hypotheses(self):
        llm = Mock()
        llm.with_structured_output.return_value.invoke.return_value = ResearchPlan(
            is_clear=True, clarification_needed="",
            questions=[ResearchQuestion(question="什么是瀑布模型？", facts=["各阶段都需要详细文档。"])])
        result = rewrite_query({"messages": [HumanMessage(content="什么是瀑布模型？")]}, llm, plan_facts=True)
        self.assertEqual(result["fact_plans"], [["什么是瀑布模型？"]])

    def test_line_range_is_extracted_from_source_not_model_paraphrase(self):
        finding = Finding(fact_id=0, chunk_id=0, quote="模型改写过的文字", start_line=1, end_line=1)
        _, result = self.exercise([EvidenceReview(findings=[finding], next_query="", parent_id="")],
                                  1, ["住宿上限"])
        self.assertEqual(result["evidence"]["0"]["quote"], "住宿上限 700 元。非本事项。")

    def test_partial_evidence_is_synthesized_without_treating_gap_as_fact(self):
        llm = Mock()
        llm.invoke.return_value = AIMessage(content="按资料中的语境，数据字典……")
        quote = "数据字典与 DFD 密不可分，共同构成逻辑模型。"
        gap = "数据字典用于描述数据库表、字段和索引。"

        result = aggregate_answers({
            "messages": [],
            "originalQuery": "什么是数据字典？",
            "agent_answers": [{
                "index": 0,
                "question": "什么是数据字典？",
                "answer": f"{quote}\n\n现有资料未能确认以下事项：{gap}",
                "evidence": {"0": {"quote": quote, "source": "高软核心问题.pdf"}},
                "gaps": [gap],
                "direct_lookup": True,
            }],
        }, llm)

        self.assertEqual(result["messages"][-1].content, "按资料中的语境，数据字典……")
        prompt_messages = llm.invoke.call_args.args[0]
        self.assertIn(quote, prompt_messages[1].content)
        self.assertIn("未核实的待查项（不是已确认的事实）", prompt_messages[1].content)
        self.assertIn(gap, prompt_messages[1].content)

    def exercise(self, reviews, budget, facts=("住宿上限", "审批人")):
        calls = []

        @tool
        def search_child_chunks(query: str) -> str:
            """Search the test corpus."""
            calls.append(query)
            if query == "差旅制度 审批人":
                return "父块 ID：approval_p1\n文件名：approval.md\n内容：审批人是主管。"
            return "父块 ID：policy_p0\n文件名：policy.md\n内容：住宿上限 700 元。非本事项。"

        @tool
        def retrieve_parent_chunks(parent_id: str) -> str:
            """Read the complete relevant section."""
            calls.append(parent_id)
            return "父块 ID：policy_p0\n文件名：policy.md\n内容：住宿上限 700 元。审批人是主管。"

        llm = Mock()
        reviewer = Mock()
        reviewer.invoke.side_effect = reviews
        checker = Mock()
        checker.invoke.side_effect = confirm_quotes
        llm.with_structured_output.side_effect = lambda schema: reviewer if schema is EvidenceReview else checker
        tools = [search_child_chunks, retrieve_parent_chunks]
        graph = build_evidence_agent(llm, tools, RunnableLambda(lambda _: {}))
        with patch.object(config, "MAX_TOOL_CALLS", budget):
            state = graph.invoke({"question": "请说明差旅要求", "question_index": 0, "facts": list(facts)})
        return calls, state["agent_answers"][0]

    def test_targeted_parent_recovers_only_missing_fact(self):
        calls, result = self.exercise([review((0, "住宿上限 700 元。"), parent="policy_p0"),
                                       review((1, "审批人是主管。"))], 2)
        self.assertEqual(calls, ["请说明差旅要求", "policy_p0"])
        self.assertEqual(result["rounds"][0]["gaps"], ["审批人"])
        self.assertEqual(result["rounds"][1]["gained"], ["1"])
        self.assertEqual(result["stop_reason"], "complete")
        first, second = result["rounds"]
        self.assertEqual(second["expanded_from"], first["returned_ids"])
        self.assertNotEqual(first["call_id"], second["call_id"])
        self.assertEqual(result["evidence"]["1"]["call_id"], second["call_id"])
        self.assertIn(result["evidence"]["1"]["evidence_id"], second["returned_ids"])

    def test_compression_retains_snapshot_and_content_address(self):
        chunk = format_chunk("child", "政策.md", "p1", "报销期限为七天。")
        msg = ToolMessage(id="tool-msg", name="search_child_chunks", tool_call_id="call-a", content=chunk)
        llm = Mock()
        llm.invoke.return_value = AIMessage(content="资料涉及报销。")
        update = compress_context({"messages": [AIMessage(id="first", content=""), msg]}, llm)
        ref = snapshot(chunk, msg.name)["id"]
        self.assertIn(ref, update["context_summary"])
        self.assertEqual(update["retrieved_contexts"], [chunk])
        self.assertEqual(chunk, format_chunk("child", "政策.md", "p1", "报销期限为七天。"))
        self.assertNotIn(ref, format_chunk("parent", "政策.md", "p1", "报销期限为七天。"))
        self.assertNotIn(ref, format_chunk("child", "政策.md", "p1", "报销期限变更。"))

    def test_budget_preserves_partial_and_rejects_fabricated_quote(self):
        calls, result = self.exercise([review((0, "住宿上限 700 元。"), (1, "总经理审批。"))], 1)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["stop_reason"], "budget")
        self.assertEqual(result["gaps"], ["审批人"])
        self.assertIn("住宿上限 700 元。", result["answer"])
        self.assertNotIn("总经理", result["answer"])

    def test_targeted_search_returns_new_document(self):
        calls, result = self.exercise([review((0, "住宿上限 700 元。"), query="差旅制度 审批人"),
                                       review((1, "审批人是主管。"))], 2)
        self.assertEqual(calls, ["请说明差旅要求", "差旅制度 审批人"])
        self.assertEqual(result["evidence"]["1"]["source"], "approval.md")
        self.assertFalse(result["gaps"])

    def test_invalid_followup_review_retains_first_round_evidence(self):
        calls, result = self.exercise(
            [review((0, "住宿上限 700 元。"), query="差旅制度 审批人"),
             OutputParserException("Incomplete assessment")], 2)
        self.assertEqual(len(calls), 2)
        self.assertEqual(result["rounds"][1]["targets"], ["审批人"])
        self.assertEqual(result["rounds"][1]["invalid_reviews"], ["extract"])
        self.assertEqual(result["gaps"], ["审批人"])
        self.assertIn("住宿上限 700 元。", result["answer"])
        self.assertEqual(result["stop_reason"], "budget")

    def test_verbatim_but_irrelevant_quote_requires_more_evidence(self):
        calls, result = self.exercise([review((0, "非本事项。")), review((0, "审批人是主管。"))], 2, ["审批人"])
        self.assertEqual(calls, ["请说明差旅要求", "policy_p0"])
        self.assertEqual(result["rounds"][0]["gained"], [])
        self.assertEqual(result["evidence"]["0"]["answer_span"], "审批人是主管。")

    def test_complete_on_first_search(self):
        calls, result = self.exercise([review((0, "住宿上限 700 元。"))], 8, ["住宿上限"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["gaps"], [])
        self.assertTrue(result["direct_lookup"])

    def test_duplicate_query_and_unknown_parent(self):
        calls, result = self.exercise([review(parent="other", query="请说明差旅要求")], 8, ["审批人"])
        self.assertEqual(calls, ["请说明差旅要求", "审批人"])
        self.assertEqual(result["stop_reason"], "no_new_evidence")
        self.assertEqual(result["evidence"], {})

    def test_zero_budget(self):
        calls, result = self.exercise([], 0)
        self.assertFalse(calls)
        self.assertEqual(result["stop_reason"], "budget")

    def test_parallel_partial_answers_reach_chat_and_next_turn_resets_plans(self):
        @tool
        def search_child_chunks(query: str) -> str:
            """Search the test corpus."""
            if query == "出差住宿":
                return "父块 ID：p1\n文件名：policy.md\n内容：住宿上限 700 元。"
            return "NO_RELEVANT_CHUNKS"

        plans = [
            ResearchQuestion(question="出差住宿", facts=["住宿上限"]),
            ResearchQuestion(question="报销审批", facts=["审批人"]),
        ]
        planner = Mock()
        planner.invoke.side_effect = [ResearchPlan(is_clear=True, questions=qs, clarification_needed="")
                                      for qs in (plans, plans[1:])]
        reviewer = Mock()
        reviewer.invoke.return_value = review((0, "住宿上限 700 元。"))
        llm = Mock()
        llm.invoke.side_effect = [
            AIMessage(content="住宿上限 700 元；现有资料没有说明审批人。"),
            AIMessage(content="现有资料没有说明审批人。"),
        ]
        checker = Mock()
        checker.invoke.side_effect = confirm_quotes
        llm.with_structured_output.side_effect = {QuoteCheck: checker, ResearchPlan: planner,
                                                 EvidenceReview: reviewer}.__getitem__
        system = Mock()
        system.agent_graph = create_agent_graph(llm, [search_child_chunks])
        cfg = {"configurable": {"thread_id": "test"}, "metadata": {"request_id": "a" * 32}}
        system.get_config.return_value = cfg
        chat = ChatInterface(system)
        with patch.object(config, "MAX_TOOL_CALLS", 1):
            final_messages = list(chat.chat("出差住宿上限和报销审批人？", []))[-1]
            self.assertEqual(len(final_messages), 1)
            first = final_messages[0]["content"]
            self.assertIn("住宿上限 700 元", first)
            self.assertIn("本次检索尚未核实：审批人。", first)
            msg = system.agent_graph.get_state(cfg).values["messages"][-1]
            ref, = MARKER.findall(msg.content)
            entry = msg.additional_kwargs["citations"][ref]
            trace = msg.additional_kwargs["trace"]
            self.assertEqual(trace["request_id"], cfg["metadata"]["request_id"])
            events = {r["call_id"]: r for q in trace["subquestions"] for r in q["rounds"]}
            self.assertIn(ref, events[entry["origins"][0]["call_id"]]["returned_ids"])
            self.assertIn("<details><summary>查看原文", first)
            self.assertIn(entry["origins"][0]["call_id"], first)
            second = list(chat.chat("谁审批？", []))[-1][-1]["content"]
        self.assertNotIn("700", second)
        answers = system.agent_graph.get_state(cfg).values["agent_answers"]
        self.assertEqual([a["question"] for a in answers], ["报销审批"])
