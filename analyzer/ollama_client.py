"""Local Ollama AI analyzer optimized for 4 GB VRAM with resilient rule-based fallback."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import httpx

from config import settings
from database import get_unanalyzed_comments, init_db, update_comment_analysis

logger = logging.getLogger(__name__)

VALID_SENTIMENTS = {"negative", "neutral", "positive"}
VALID_URGENCIES = {"high", "medium", "low"}
VALID_CATEGORIES = {
    "darsliklar",
    "o'qituvchilar_maoshi",
    "infratuzilma",
    "korrupsiya",
    "it_tizimlar",
    "qabul_va_imtihon",
    "boshqa",
}

SYSTEM_PROMPT = """Sen O'zbekiston Respublikasi Ta'lim va ilm-fan vazirligi uchun ijtimoiy tarmoq izohlarini tahlil qiluvchi AI tahlilchisan.
Foydalanuvchi izohini (o'zbek lotin, o'zbek kirill yoki rus tilida bo'lishi mumkin) tahlil qilib, FAQAT quyidagi JSON formatida javob qaytar:

{
  "sentiment": "negative" | "neutral" | "positive",
  "urgency": "high" | "medium" | "low",
  "category": "darsliklar" | "o'qituvchilar_maoshi" | "infratuzilma" | "korrupsiya" | "it_tizimlar" | "qabul_va_imtihon" | "boshqa",
  "region": "Hudud nomi (masalan: Toshkent, Farg'ona, Samarqand) yoki null",
  "summary_uz": "Muammoning yoki fikrning mohiyati 1 ta qisqa o'zbekcha jumlada"
}

Qoidalar:
- Korrupsiya, pora, majburiy pul yig'ish, favqulodda holat (isitish yo'qligi, xavf) yoki ommaviy e'tiroz bo'lsa urgency = "high" bo'lsin.
- Agar izohda viloyat/shahar nomi aniq yozilmagan bo'lsa, region = null bo'lsin.
- Hech qanday qo'shimcha matn yozma, faqat toza JSON qaytar."""

# Region normalization map (Uzbek Latin, Cyrillic, Russian)
REGION_PATTERNS: List[Tuple[str, Tuple[str, ...]]] = [
    ("Toshkent", ("toshkent", "ташкент", "тошкент")),
    ("Farg'ona", ("farg'ona", "fargona", "фарғона", "ферган")),
    ("Samarqand", ("samarqand", "самарқанд", "самарканд")),
    ("Andijon", ("andijon", "андижон", "андижан")),
    ("Namangan", ("namangan", "наманган")),
    ("Qashqadaryo", ("qashqadaryo", "қашқадарё", "кашкадар", "chiroqchi", "qarshi shah", "qarshi tuman")),
    ("Surxondaryo", ("surxondaryo", "сурхондарё", "сурхандар", "boysun", "termiz")),
    ("Buxoro", ("buxoro", "бухоро", "бухар")),
    ("Xorazm", ("xorazm", "хоразм", "хорезм", "urganch")),
    ("Navoiy", ("navoiy", "навоий", "навои")),
    ("Jizzax", ("jizzax", "жиззах", "джизак")),
    ("Sirdaryo", ("sirdaryo", "сирдарё", "сырдар", "guliston")),
    ("Qoraqalpog'iston", ("qoraqalpog", "қорақалпоғ", "каракалпак", "nukus", "нукус")),
]


def check_ollama_status() -> Dict[str, Any]:
    """Check if local Ollama server is running and whether the configured model is pulled."""
    url = f"{settings.ollama_base_url.rstrip('/')}/api/tags"
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(url)
            resp.raise_for_status()
            data = resp.json()
            models = [m.get("name", "") for m in data.get("models", [])]
            has_model = any(
                m == settings.ollama_model or m.startswith(f"{settings.ollama_model}:")
                for m in models
            )
            return {
                "available": True,
                "base_url": settings.ollama_base_url,
                "configured_model": settings.ollama_model,
                "model_ready": has_model,
                "installed_models": models,
                "error": None if has_model else f"Model '{settings.ollama_model}' topilmadi. `ollama pull {settings.ollama_model}` bajaring.",
            }
    except Exception as exc:
        return {
            "available": False,
            "base_url": settings.ollama_base_url,
            "configured_model": settings.ollama_model,
            "model_ready": False,
            "installed_models": [],
            "error": str(exc),
        }


def _extract_json_block(raw_text: str) -> Dict[str, Any]:
    """Parse JSON safely even if wrapped in markdown fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def _detect_region(text: str) -> Optional[str]:
    low = text.lower()
    for canonical, patterns in REGION_PATTERNS:
        if any(p in low for p in patterns):
            return canonical
    return None


def _normalize_result(data: Dict[str, Any], original_text: str) -> Dict[str, Any]:
    sentiment = str(data.get("sentiment", "neutral")).strip().lower()
    if sentiment not in VALID_SENTIMENTS:
        sentiment = "neutral"

    urgency = str(data.get("urgency", "low")).strip().lower()
    if urgency not in VALID_URGENCIES:
        urgency = "low"

    category = str(data.get("category", "boshqa")).strip().lower()
    if category not in VALID_CATEGORIES:
        category = "boshqa"

    region_raw = data.get("region")
    region: Optional[str]
    if region_raw is None or str(region_raw).strip().lower() in ("", "null", "none", "noma'lum", "yo'q"):
        region = _detect_region(original_text)
    else:
        region = _detect_region(str(region_raw)) or str(region_raw).strip()

    summary_uz = str(data.get("summary_uz") or "").strip()
    if not summary_uz:
        summary_uz = original_text[:110].strip() + ("..." if len(original_text) > 110 else "")

    return {
        "sentiment": sentiment,
        "urgency": urgency,
        "category": category,
        "region": region,
        "summary_uz": summary_uz,
    }


def _fallback_analyze(text: str) -> Dict[str, Any]:
    """Resilient deterministic Uzbek/Russian fallback analyzer when Ollama is offline."""
    low = text.lower()
    region = _detect_region(text)

    # Category classification
    if any(k in low for k in ("pora", "korrup", "pul yig", "noqonuniy pul", "взятк", "корруп", "побор")):
        category = "korrupsiya"
    elif any(k in low for k in ("darslik", "kitob", "дарслик", "учебник", "китоб")):
        category = "darsliklar"
    elif any(k in low for k in ("maosh", "oylik", "ustama", "зарплат", "надбавк", "маош", "ойлик")):
        category = "o'qituvchilar_maoshi"
    elif any(k in low for k in ("emaktab", "kundalik", "sayt", "platforma", "internet", "онлайн", "сайт", "zavis", "завис", "elektron", "raqamlashtir")):
        category = "it_tizimlar"
    elif any(k in low for k in ("qabul", "imtihon", "dtm", "uzbmb", "abituriyent", "абитуриент", "экзамен", "kvota", "kontrakt", "вуз")):
        category = "qabul_va_imtihon"
    elif any(k in low for k in ("isitish", "bino", "sinf", "deraza", "ta'mir", "quril", "sport zal", "отоплен", "здани")):
        category = "infratuzilma"
    else:
        category = "boshqa"

    # Sentiment classification
    pos_hits = sum(
        1
        for k in (
            "rahmat",
            "xursand",
            "yaxshi",
            "zamonaviy",
            "qulay",
            "motivatsiya",
            "o'z vaqtida",
            "спасибо",
            "отлично",
            "хорошо",
        )
        if k in low
    )
    neg_hits = sum(
        1
        for k in (
            "pora",
            "korrup",
            "majburiy",
            "noqonuniy",
            "yetishmay",
            "етишмай",
            "kechik",
            "ishlamay",
            "qotib",
            "zavis",
            "завис",
            "xato",
            "singan",
            "norozilik",
            "qimmat",
            "қиммат",
            "past",
            "muammo",
            "проблем",
            "срочно",
            "zudlik",
        )
        if k in low
    )

    if neg_hits > pos_hits:
        sentiment = "negative"
    elif pos_hits > neg_hits:
        sentiment = "positive"
    else:
        sentiment = "neutral"

    # Urgency classification
    high_triggers = (
        "pora",
        "korrup",
        "majburiy pul",
        "noqonuniy pul",
        "zudlik",
        "срочно",
        "isitish",
        "ommaviy",
        "norozilik",
        "tekshir",
        "завис",
        "дедлайн",
        "взятк",
    )
    if category == "korrupsiya" or any(k in low for k in high_triggers):
        urgency = "high"
    elif sentiment == "negative":
        urgency = "medium"
    else:
        urgency = "low"

    # Concise Uzbek summary
    region_prefix = f"{region}da " if region else ""
    summary_map = {
        "korrupsiya": f"{region_prefix}ta'lim muassasasida korrupsiya va noqonuniy pul yig'ish holati bo'yicha shoshilinch shikoyat.",
        "darsliklar": f"{region_prefix}darsliklar yetishmasligi va sifati bo'yicha murojaat.",
        "o'qituvchilar_maoshi": (
            f"{region_prefix}o'qituvchilarga ustama to'lovlari ijobiy baholandi."
            if sentiment == "positive"
            else f"{region_prefix}o'qituvchilar maoshi va ustama pullari kechikishi yuzasidan shikoyat."
        ),
        "infratuzilma": (
            f"{region_prefix}yangi maktab binosi va sharoitlari ijobiy baholandi."
            if sentiment == "positive"
            else f"{region_prefix}maktab binosi, isitish tizimi yoki sinf xonalari yetishmasligi bo'yicha muammo."
        ),
        "it_tizimlar": (
            f"{region_prefix}ta'limda raqamlashtirish va elektron tizimlar ijobiy baholandi."
            if sentiment == "positive"
            else f"{region_prefix}ta'lim IT platformalari (eMaktab/portal) uzilishi va internet muammosi."
        ),
        "qabul_va_imtihon": (
            f"{region_prefix}OTM qabul va ro'yxatdan o'tish tizimida shoshilinch muammo."
            if sentiment == "negative"
            else f"{region_prefix}OTM qabul kvotalari va imtihon tartibi bo'yicha savol."
        ),
        "boshqa": f"{region_prefix}ta'lim jarayoni bo'yicha fuqarolar murojaati.",
    }
    summary_uz = summary_map.get(category, text[:110].strip())

    return {
        "sentiment": sentiment,
        "urgency": urgency,
        "category": category,
        "region": region,
        "summary_uz": summary_uz,
        "analysis_source": "fallback",
    }


def analyze_comment(text: str, content_title: str = "", use_ollama: bool = True) -> Dict[str, Any]:
    """Analyze a single comment with local Ollama; fallback gracefully if Ollama is unavailable."""
    if not use_ollama:
        return _fallback_analyze(text)

    user_content = f"Mavzu: {content_title}\nIzoh: {text}" if content_title else f"Izoh: {text}"
    payload = {
        "model": settings.ollama_model,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.1,
            "num_ctx": 2048,
            "num_predict": 220,
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    }

    url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
    try:
        with httpx.Client(timeout=settings.ollama_timeout) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            body = resp.json()
            raw_content = body.get("message", {}).get("content", "")
            parsed = _extract_json_block(raw_content)
            normalized = _normalize_result(parsed, text)
            normalized["analysis_source"] = "ollama"
            return normalized
    except Exception as exc:
        logger.warning("Ollama unavailable or failed (%s); using fallback analyzer.", exc)
        return _fallback_analyze(text)


def analyze_pending_comments(limit: int = 50) -> Dict[str, Any]:
    """Process unanalyzed comments (is_analyzed=0) sequentially and update SQLite."""
    init_db()
    pending = get_unanalyzed_comments(limit=limit)
    status = check_ollama_status()
    ollama_ready = bool(status.get("available") and status.get("model_ready"))
    if not ollama_ready:
        logger.warning("Ollama model '%s' not ready (%s); running batch in fallback mode.", settings.ollama_model, status.get("error"))

    processed = 0
    ollama_count = 0
    fallback_count = 0

    for item in pending:
        result = analyze_comment(
            item["text"],
            content_title=item.get("content_title", ""),
            use_ollama=ollama_ready,
        )
        update_comment_analysis(
            comment_id=item["id"],
            sentiment=result["sentiment"],
            urgency=result["urgency"],
            category=result["category"],
            region=result["region"],
            summary_uz=result["summary_uz"],
            analysis_source=result.get("analysis_source", "ollama"),
        )
        processed += 1
        if result.get("analysis_source") == "ollama":
            ollama_count += 1
        else:
            fallback_count += 1

    return {
        "processed": processed,
        "ollama_analyzed": ollama_count,
        "fallback_analyzed": fallback_count,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Ollama status:", check_ollama_status())
    print("Analysis run:", analyze_pending_comments(limit=50))
