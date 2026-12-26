"""Strict Pydantic v2 schemas for Generative AI structured outputs and grounding."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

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


class CommentAnalysis(BaseModel):
    """Validated structured output returned by the local LLM (or fallback) for a single comment."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    sentiment: SentimentType
    urgency: UrgencyType
    category: CategoryType
    region: Optional[str] = Field(
        default=None,
        description="Hudud nomi (masalan, Toshkent, Farg'ona) yoki matnda bo'lmasa None",
    )
    summary_uz: str = Field(
        ...,
        min_length=3,
        max_length=300,
        description="Muammo yoki fikr mohiyati 1 qisqa o'zbekcha jumlada",
    )
    evidence_quote: str = Field(
        ...,
        min_length=2,
        max_length=260,
        description="Asl izohdan aynan olingan qisqa iqtibos (grounding uchun)",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model ishonchlilik darajasi (0.0 dan 1.0 gacha)",
    )

    @field_validator("sentiment", "urgency", "category", mode="before")
    @classmethod
    def _normalize_lower(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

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
    def _enforce_urgency_guardrail(self) -> "CommentAnalysis":
        """Positive gratitude or neutral informational queries are always low urgency."""
        if self.sentiment in ("positive", "neutral") and self.category != "korrupsiya":
            self.urgency = "low"
        return self
