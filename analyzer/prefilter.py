"""High-recall deterministic prefilter that skips only truly trivial comments before LLM inference.

Guarantee: Short complaints, allegations, questions, and ambiguous comments are NEVER skipped.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

from analyzer.schemas import CommentAnalysis

# Standalone trivial acknowledgments / reactions (Uzbek Latin, Cyrillic, Russian, English)
TRIVIAL_POSITIVE_PHRASES = {
    "rahmat", "raxmat", "katta rahmat", "katta raxmat", "rahmat katta", "raxmat katta",
    "рахмат", "катта рахмат", "спасибо", "спасибо большое", "большое спасибо",
    "zo'r", "zor", "zўr", "зўр", "super", "супер", "klass", "класс", "a'lo", "alo",
    "аъло", "yaxshi", "яхши", "ajoyib", "ажойиб", "ofarin", "офарин", "barakalla",
    "баракалла", "молодцы", "отлично", "хорошо", "круто", "браво", "bravo",
    "omad", "омад", "удачи", "thanks", "thank you", "great", "nice", "good",
}

TRIVIAL_NEUTRAL_PHRASES = {
    "ok", "okay", "ок", "окей", "xo'p", "xop", "хўп", "хоп", "tushunarli", "тушунарли",
    "понятно", "ясно", "ha", "xa", "ҳа", "да", "yoq", "yo'q", "йўқ", "нет",
    "salom", "салом", "assalomu alaykum", "ассалому алайкум", "привет", "здравствуйте",
    "+", "++", "+++", "1", "0", ".", "..", "...", "-", "—", "!", "!!", "!!!",
}

# Safety net: if ANY complaint/issue/OTM/question signal is present, ALWAYS send to LLM!
SUBSTANTIVE_GUARD_TOKENS = (
    "?", "pora", "побор", "взят", "korrup", "корруп", "tamagir", "тамагир", "pul", "пул",
    "sovuq", "совуқ", "холод", "isitish", "иситиш", "отопл", "yo'q", "йўқ", "нет ",
    "ishlamay", "ишламай", "не работ", "qotib", "завис", "xato", "хато", "ошибк",
    "muammo", "муаммо", "проблем", "kechik", "кечик", "задерж", "yetishmay", "етишмай",
    "не хват", "maosh", "маош", "oylik", "ойлик", "зарплат", "darslik", "дарслик",
    "учебник", "maktab", "мактаб", "школ", "emaktab", "kundalik", "qabul", "қабул",
    "imtihon", "имтиҳон", "экзамен", "direktor", "директор", "vazir", "вазир",
    "yordam", "ёрдам", "помог", "срочно", "zudlik", "зудлик", "shikoyat", "шикоят",
    "жалоб", "noroz", "нороз", "qimmat", "қиммат", "singan", "синган", "ta'mir",
    "таъмир", "ремонт", "internet", "интернет",
    # OTM (Higher Education) domain guard tokens
    "kontrakt", "контракт", "grant", "грант", "stipendiya", "стипендия", "hemis", "хемис",
    "ytt", "yotoqxona", "ётоқхона", "общежит", "otm", "отм", "talaba", "талаба",
    "студент", "rektor", "ректор", "dekan", "декан", "sessiya", "сессия",
    "kredit", "кредит", "modul", "модул", "perevod", "перевод", "diplom", "диплом",
    "kvota", "квота", "dtm", "дтм", "uzbmb", "abituriyent", "абитуриент",
)

# Strip emojis, punctuation, whitespace to inspect remaining alphanumeric core
_ALNUM_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁёЎўҚқҒғҲҳ']+")
_CLEAN_PHRASE_RE = re.compile(r"[^\w\s']+", flags=re.UNICODE)


def prefilter_comment(text: str, prompt_version: str = "sentiment_v2") -> Optional[Dict[str, Any]]:
    """Return a validated CommentAnalysis dict if text is 100% trivial; otherwise return None (send to LLM)."""
    raw = (text or "").strip()
    if not raw:
        return _build_trivial_result(raw or "-", "neutral", "other", "Bo'sh yoki mazmunsiz izoh.", prompt_version)

    low = raw.lower()

    # Never prefilter longer comments (> 45 chars could contain real feedback/complaints)
    if len(raw) > 45:
        return None

    # Never prefilter if ANY substantive complaint/question/education keyword is present
    if any(tok in low for tok in SUBSTANTIVE_GUARD_TOKENS):
        return None

    # Pure emojis / punctuation / symbols / whitespace (no letters or digits)
    alnum_tokens = _ALNUM_RE.findall(raw)
    if not alnum_tokens:
        return _build_trivial_result(
            raw,
            sentiment="neutral",
            intent_type="other",
            summary_uz="Faqat emoji yoki belgilardan iborat qisqa reaksiya.",
            prompt_version=prompt_version,
        )

    # Pure digits (e.g. "123", "5")
    if all(tok.isdigit() for tok in alnum_tokens):
        return _build_trivial_result(
            raw,
            sentiment="neutral",
            intent_type="other",
            summary_uz="Raqamli qisqa izoh (mazmunsiz).",
            prompt_version=prompt_version,
        )

    # Normalize phrase by stripping punctuation/emojis
    clean_phrase = " ".join(_CLEAN_PHRASE_RE.sub(" ", low).split())

    if clean_phrase in TRIVIAL_POSITIVE_PHRASES:
        return _build_trivial_result(
            raw,
            sentiment="positive",
            intent_type="praise",
            summary_uz="Qisqa ijobiy minnatdorlik yoki maqtov bildirildi.",
            prompt_version=prompt_version,
        )

    if clean_phrase in TRIVIAL_NEUTRAL_PHRASES:
        return _build_trivial_result(
            raw,
            sentiment="neutral",
            intent_type="other",
            summary_uz="Qisqa neytral tasdiq yoki salomlashuv.",
            prompt_version=prompt_version,
        )

    # Anything uncertain MUST go to Qwen!
    return None


def _build_trivial_result(
    raw_text: str,
    sentiment: str,
    intent_type: str,
    summary_uz: str,
    prompt_version: str,
) -> Dict[str, Any]:
    validated = CommentAnalysis(
        sentiment=sentiment,  # type: ignore[arg-type]
        urgency="low",
        category="boshqa",
        intent_type=intent_type,  # type: ignore[arg-type]
        region=None,
        summary_uz=summary_uz,
        evidence_quote=raw_text[:120] or "-",
        confidence=0.95,
    )
    out = validated.model_dump()
    out.update(
        {
            "analysis_source": "skipped_trivial",
            "model_name": "trivial-prefilter",
            "prompt_version": prompt_version,
            "latency_ms": 0.05,
            "is_prefiltered": True,
            "cache_hit": False,
        }
    )
    return out
