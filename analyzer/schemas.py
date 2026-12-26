"""Strict Pydantic v2 schemas for single and batched Generative AI structured outputs and grounding."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "v2.1"

SentimentType = Literal["negative", "neutral", "positive"]
UrgencyType = Literal["high", "medium", "low"]
CategoryType = Literal[
    "darsliklar",
    "o'qituvchilar_maoshi",
    "infratuzilma",
    "korrupsiya",
    "it_tizimlar",
    "qabul_va_imtihon",
    "boshqa",
]
IntentType = Literal[
    "complaint",
    "suggestion",
    "question",
    "praise",
    "allegation",
    "other",
]


class CommentAnalysis(BaseModel):
    """Validated structured output returned by the local LLM (or prefilter/cache/fallback) for a comment."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    sentiment: SentimentType
    urgency: UrgencyType
    category: CategoryType
    intent_type: IntentType = Field(
        default="other",
        description="Izoh turi: complaint | suggestion | question | praise | allegation | other",
    )
    region: Optional[str] = Field(
        default=None,
        description="Hudud nomi (faqat matnda aniq yozilgan bo'lsa) yoki None",
    )
    summary_uz: str = Field(
        ...,
        min_length=3,
        max_length=300,
        description="Muammo yoki fikr mohiyati 1 qisqa o'zbekcha jumlada",
    )
    evidence_quote: str = Field(
        ...,
        min_length=1,
        max_length=260,
        description="Asl izoh matnidan aynan olingan qisqa iqtibos (grounding uchun)",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model ishonchlilik darajasi (0.0 dan 1.0 gacha)",
    )

    @field_validator("sentiment", "urgency", "category", "intent_type", mode="before")
    @classmethod
    def _normalize_lower(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("intent_type", mode="before")
    @classmethod
    def _default_intent(cls, value: object) -> object:
        valid = {"complaint", "suggestion", "question", "praise", "allegation", "other"}
        if isinstance(value, str) and value.strip().lower() in valid:
            return value.strip().lower()
        return "other"

    @field_validator("region", mode="before")
    @classmethod
    def _normalize_region(cls, value: object) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        if text.lower() in ("", "null", "none", "noma'lum", "yo'q", "n/a"):
            return None
        return text

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp_confidence(cls, value: object) -> float:
        try:
            num = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 0.7
        if num > 1.0 and num <= 100.0:
            num = num / 100.0
        return round(max(0.0, min(1.0, num)), 3)

    @model_validator(mode="after")
    def _enforce_business_guardrails(self) -> "CommentAnalysis":
        """Positive gratitude or neutral informational queries are always low urgency."""
        if self.sentiment in ("positive", "neutral") and self.category != "korrupsiya":
            self.urgency = "low"
        if self.intent_type == "other":
            if self.category == "korrupsiya":
                self.intent_type = "allegation"
            elif self.sentiment == "positive":
                self.intent_type = "praise"
            elif self.sentiment == "negative":
                self.intent_type = "complaint"
        return self


class BatchCommentAnalysisItem(CommentAnalysis):
    """Single item inside a batched multi-comment LLM response."""

    item_index: int = Field(..., ge=0)


class BatchCommentAnalysis(BaseModel):
    """Strict Pydantic v2 container for batch_size > 1 LLM responses."""

    model_config = ConfigDict(extra="ignore")
    results: List[BatchCommentAnalysisItem]
