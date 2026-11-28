from typing import List
from pydantic import BaseModel, Field

class QueryAnalysis(BaseModel):
    is_clear: bool = Field(
        description="判断用户的问题是否清晰且可以回答。"
    )
    questions: List[str] = Field(
        description="改写后完整、独立的问题列表。"
    )
    clarification_needed: str = Field(
        description="问题不清晰时，对需要澄清内容的说明。"
    )


class ResearchQuestion(BaseModel):
    question: str = Field(description="完整独立的子问题")
    facts: list[str] = Field(description="回答它必须查清的每一项事实。保留对象和限定条件，不填写猜测的答案")


class ResearchPlan(BaseModel):
    is_clear: bool
    questions: list[ResearchQuestion]
    clarification_needed: str


class Finding(BaseModel):
    fact_id: int = Field(description="本轮待查事实的编号")
    chunk_id: int = Field(description="本轮片段编号")
    quote: str = Field(default="", description="优先用起止行号定位引文。未提供行号时才填写逐字摘录")
    start_line: int | None = Field(default=None, description="支持事实的连续原文起始行号，从1开始")
    end_line: int | None = Field(default=None, description="同一片段内的结束行号，含此行")


class EvidenceReview(BaseModel):
    findings: list[Finding] = Field(description="仅列有直接证据的事实。相关但不足以回答时，留作缺口")
    next_query: str = Field(description="针对剩余缺口的不同检索词；无有效补查方向时留空")
    parent_id: str = Field(description="需要展开已看到的片段时填写片段的实际父块 ID，否则留空")


class ConfirmedFact(BaseModel):
    fact_id: int
    answer_span: str = Field(description="直接回答该事实的连续原文。保留数值、单位或名称")


class QuoteCheck(BaseModel):
    confirmed: list[ConfirmedFact] = Field(description="仅列引文单独足以回答的事实。证据不足时返回空列表")
    direct_lookup: bool = Field(description="问题仅查询一项明示事实，一条引文即可独立作答。需要解释、翻译、计算、比较、列举或综合时为 false")
