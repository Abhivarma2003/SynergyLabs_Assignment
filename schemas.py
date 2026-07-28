"""
Step 1: Evaluation schema.
Every judge call must resolve into one of these Pydantic models, never
freeform text. This is what makes the pipeline machine-readable and
aggregatable.
"""
from typing import Optional, Literal
from pydantic import BaseModel, Field, field_validator


class CriterionScore(BaseModel):
    criterion: str
    score: int = Field(..., ge=1, le=5, description="1=very poor, 5=excellent")
    rationale: str = Field(..., min_length=1)

    @field_validator("rationale")
    @classmethod
    def rationale_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("rationale must not be empty (forces grounding, blocks sycophancy)")
        return v


class PointwiseVerdict(BaseModel):
    """Reference-based or reference-free single-answer scoring."""
    mode: Literal["pointwise"] = "pointwise"
    criteria_scores: list[CriterionScore]
    overall_score: float = Field(..., ge=1, le=5)
    verdict: Literal["pass", "fail", "borderline"]
    confidence: float = Field(..., ge=0, le=1)
    flags: list[str] = Field(default_factory=list, description="e.g. 'hallucination', 'unsafe'")


class PairwiseVerdict(BaseModel):
    """A-vs-B comparison verdict for one ordering of the pair."""
    mode: Literal["pairwise"] = "pairwise"
    criteria_scores_a: list[CriterionScore]
    criteria_scores_b: list[CriterionScore]
    winner: Literal["A", "B", "tie"]
    confidence: float = Field(..., ge=0, le=1)
    rationale_summary: str


class JudgeCallLog(BaseModel):
    """Audit record for a single raw API call (Step 4)."""
    timestamp: str
    case_id: str
    mode: str
    prompt: str
    raw_response: str
    parsed_ok: bool
    parse_error: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
