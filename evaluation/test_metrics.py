"""Offline regression tests for the benchmark's denominators and source matching."""
import sys
import unittest
from unittest.mock import Mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project"))
from evaluate import compare_agents, evidence_hits, grade_answer, load_cases, summarize


class MetricsTest(unittest.TestCase):
    def test_extra_point_verdict_does_not_override_failed_refusal(self):
        judge = Mock()
        judge.invoke.return_value.model_dump.return_value = {
            "meets_points": [True], "refused": False,
            "claims": [{"text": "原配电池是 CR2025。", "supported": False}],
        }
        row = {"answer": "原配电池是 CR2025。", "contexts": []}
        grade_answer(judge, {"turns": ["原配电池型号？"], "points": []}, row)
        self.assertFalse(row["correct"])
        self.assertEqual(row["grade"]["meets_points"], [])
        self.assertEqual(row["grade"]["unexpected_point_verdicts"], [True])

    def test_pair_gold_recovery_separately_from_planner_facts(self):
        before = {"id": "a", "category": "single", "status": "ok", "mode": "agent", "correct": False,
                  "grade": {"meets_points": [True, False]}, "calls": 1, "latency_s": 2}
        after = {**before, "mode": "evidence_agent", "correct": True, "grade": {"meets_points": [True, True]},
                 "calls": 2, "research": [{"rounds": [{"gained": ["0"]}, {"gained": ["1", "2"]}]}]}
        pair, = compare_agents([before, after])
        self.assertEqual(pair["additional_tool_calls"], 1)
        self.assertEqual(pair["recovered_gold_points"], 1)
        self.assertEqual(pair["facts_found_after_first_call"], 2)

    def test_duplicate_and_wrong_source_do_not_complete_cross_document_case(self):
        case = next(c for c in load_cases() if c["id"] == "deadlines")
        first, second = case["evidence"]
        chunk = f"文件名：{first['source']}\n内容：{first['quote']}"
        wrong_source = f"文件名：{first['source']}\n内容：{second['quote']}"
        self.assertEqual(evidence_hits(case, [chunk, chunk, wrong_source]), [True, False])

    def test_error_is_in_accuracy_denominator_but_has_no_claims_or_timing(self):
        rows = [
            {"status": "ok", "correct": True, "category": "cross_document",
             "hits": [True, False], "calls": 2, "latency_s": 4,
             "grade": {"claims": [{"supported": True}]}},
            {"status": "error", "category": "unanswerable"},
        ]
        summary = summarize(rows)
        self.assertEqual(summary["accuracy"], .5)
        self.assertEqual(summary["evidence_recall"], .5)
        self.assertEqual(summary["correct_refusal_rate"], 0)
        self.assertEqual(summary["p95_latency_s"], 4)
        self.assertEqual(summary["mean_tool_calls"], 2)

    def test_pure_refusal_has_no_fact_or_evidence_denominator(self):
        row = {"status": "ok", "correct": True, "category": "unanswerable",
               "hits": [], "grade": {"claims": []}, "calls": 1, "latency_s": 2}
        summary = summarize([row])
        self.assertEqual(summary["correct_refusal_rate"], 1)
        self.assertIsNone(summary["unsupported_claim_rate"])
        self.assertIsNone(summary["evidence_recall"])
