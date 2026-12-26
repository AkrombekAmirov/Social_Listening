"""Local Ollama AI analyzer (4 GB VRAM GPU-first with auto-tuning) + Pydantic v2 structured outputs, modular prompts, retry/backoff, and safe reanalysis CLI."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from pydantic import ValidationError

from analyzer.schemas import CommentAnalysis
from config import BASE_DIR, settings
from database import (
    get_comments_for_reanalysis,
    get_latest_latency_ms,
    get_unanalyzed_comments,
    init_db,
    update_comment_analysis,
)
from utils.alerts import dispatch_high_urgency_alerts
from utils.logger import get_logger, log_event

logger = get_logger("social_listening.analyzer")

PROMPTS_DIR = BASE_DIR / "analyzer" / "prompts"

# 4 GB VRAM profiles for NVIDIA RTX 3050 Ti Laptop
VRAM_PROFILES: Dict[str, Dict[str, int]] = {
    "safe_min": {"num_ctx": 1024, "num_batch": 128},
    "balanced": {"num_ctx": 2048, "num_batch": 256},
    "max_vram": {"num_ctx": 4096, "num_batch": 512},
}

# Step-down order when CPU offload or OOM/timeout is detected on 4 GB VRAM
_PROFILE_STEP_DOWN = {
    "max_vram": "balanced",
    "balanced": "safe_min",
    "safe_min": "safe_min",
}

# Runtime observability state
_runtime_state: Dict[str, Any] = {
    "active_vram_profile": settings.ollama_num_ctx_profile
    if settings.ollama_num_ctx_profile in VRAM_PROFILES
    else "balanced",
    "last_latency_ms": None,
}


def build_ollama_options(vram_profile: Optional[str] = None) -> Tuple[Dict[str, Any], str]:
    """Build GPU-first Ollama options for the selected 4 GB VRAM profile."""
    profile_name = (vram_profile or _runtime_state["active_vram_profile"] or "balanced").strip().lower()
    if profile_name not in VRAM_PROFILES:
        profile_name = "balanced"
    profile = VRAM_PROFILES[profile_name]
    options: Dict[str, Any] = {
        "num_gpu": settings.ollama_num_gpu,
        "num_ctx": profile["num_ctx"],
        "num_batch": profile["num_batch"],
        "temperature": 0.1,
    }
    return options, profile_name


# Keep backward-compatible constant for balanced default
OLLAMA_GPU_OPTIONS: Dict[str, Any] = build_ollama_options("balanced")[0]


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


def load_system_prompt(prompt_version: Optional[str] = None) -> Tuple[str, str]:
    """Load modular prompt text from analyzer/prompts/<version>.txt."""
    version = (prompt_version or settings.prompt_version or "sentiment_v2").strip()
    prompt_path = PROMPTS_DIR / f"{version}.txt"
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8").strip(), version


def _find_ollama_binary() -> Optional[str]:
    found = shutil.which("ollama")
    if found:
        return found
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe",
        Path("C:/Program Files/Ollama/ollama.exe"),
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return None


def get_ollama_gpu_processor() -> str:
    """Inspect active Ollama GPU offload ratio via /api/ps and safely fallback to `ollama ps` CLI."""
    try:
        url = f"{settings.ollama_base_url.rstrip('/')}/api/ps"
        with httpx.Client(timeout=2.0) as client:
            resp = client.get(url)
            if resp.status_code == 200:
                models = resp.json().get("models", [])
                if models:
                    m = models[0]
                    size = m.get("size") or 0
                    size_vram = m.get("size_vram") or 0
                    if size > 0:
                        gpu_pct = int(round((size_vram / size) * 100))
                        if gpu_pct >= 99:
                            return "100% GPU"
                        if gpu_pct <= 0:
                            return "100% CPU"
                        return f"{gpu_pct}% GPU / {100 - gpu_pct}% CPU"
                    return "loaded"
    except Exception:
        pass

    ollama_bin = _find_ollama_binary()
    if not ollama_bin:
        return "unavailable"
    try:
        proc = subprocess.run(
            [ollama_bin, "ps"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if len(lines) >= 2:
            m = re.search(r"(\d+%\s*(?:GPU|CPU)(?:/\d+%\s*(?:GPU|CPU))?)", lines[1], flags=re.IGNORECASE)
            if m:
                return m.group(1)
            return "loaded"
        return "idle (no model loaded)"
    except Exception:
        return "unavailable"


def is_full_gpu(gpu_processor: str) -> bool:
    """Return True if processor string indicates 100% GPU offload (no CPU spillover)."""
    low = (gpu_processor or "").lower()
    return "100% gpu" in low and "cpu" not in low


def get_runtime_telemetry() -> Dict[str, Any]:
    return {
        "active_vram_profile": _runtime_state["active_vram_profile"],
        "last_latency_ms": _runtime_state["last_latency_ms"],
    }


def check_ollama_status() -> Dict[str, Any]:
    """Check if local Ollama server is running, model is pulled, and report GPU processor state."""
    url = f"{settings.ollama_base_url.rstrip('/')}/api/tags"
    gpu_processor = get_ollama_gpu_processor()
    last_lat = _runtime_state["last_latency_ms"]
    if last_lat is None:
        try:
            last_lat = get_latest_latency_ms()
        except Exception:
            last_lat = None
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
                "status": "ready" if has_model else "model_missing",
                "base_url": settings.ollama_base_url,
                "configured_model": settings.ollama_model,
                "model_ready": has_model,
                "installed_models": models,
                "gpu_processor": gpu_processor,
                "vram_profile": _runtime_state["active_vram_profile"],
                "last_latency_ms": last_lat,
                "prompt_version": settings.prompt_version,
                "error": None if has_model else f"Model '{settings.ollama_model}' topilmadi. `ollama pull {settings.ollama_model}` bajaring.",
            }
    except Exception as exc:
        return {
            "available": False,
            "status": "offline",
            "base_url": settings.ollama_base_url,
            "configured_model": settings.ollama_model,
            "model_ready": False,
            "installed_models": [],
            "gpu_processor": gpu_processor,
            "vram_profile": _runtime_state["active_vram_profile"],
            "last_latency_ms": last_lat,
            "prompt_version": settings.prompt_version,
            "error": str(exc),
        }


def _truncate_comment(text: str) -> str:
    cleaned = (text or "").strip()
    max_len = settings.max_comment_chars
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[:max_len].rstrip()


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


def _extract_evidence_quote(text: str, keywords: Tuple[str, ...]) -> str:
    """Extract a real verbatim grounding snippet from the comment text."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    for sent in sentences:
        low = sent.lower()
        if any(k in low for k in keywords):
            return sent[:180].strip()
    first = sentences[0] if sentences else text.strip()
    return first[:180].strip() or text[:100].strip()


def _fallback_analyze(text: str, prompt_version: str, latency_ms: float) -> Dict[str, Any]:
    """Resilient deterministic Uzbek/Russian fallback analyzer validated through CommentAnalysis."""
    low = text.lower()
    region = _detect_region(text)

    if any(k in low for k in ("pora", "korrup", "pul yig", "noqonuniy pul", "взятк", "корруп", "побор")):
        category = "korrupsiya"
        kw_hints = ("pora", "korrup", "pul yig", "noqonuniy", "взятк", "корруп", "побор")
    elif any(k in low for k in ("qabul", "imtihon", "dtm", "uzbmb", "abituriyent", "абитуриент", "экзамен", "kvota", "kontrakt", "вуз")):
        category = "qabul_va_imtihon"
        kw_hints = ("qabul", "imtihon", "dtm", "uzbmb", "abituriyent", "абитуриент", "экзамен", "kvota", "вуз")
    elif any(k in low for k in ("darslik", "kitob", "дарслик", "учебник", "китоб")):
        category = "darsliklar"
        kw_hints = ("darslik", "kitob", "дарслик", "учебник", "китоб")
    elif any(k in low for k in ("maosh", "oylik", "ustama", "зарплат", "надбавк", "маош", "ойлик")):
        category = "o'qituvchilar_maoshi"
        kw_hints = ("maosh", "oylik", "ustama", "зарплат", "надбавк", "маош", "ойлик")
    elif any(k in low for k in ("emaktab", "kundalik", "sayt", "platforma", "internet", "онлайн", "сайт", "zavis", "завис", "elektron", "raqamlashtir")):
        category = "it_tizimlar"
        kw_hints = ("emaktab", "kundalik", "sayt", "platforma", "internet", "онлайн", "сайт", "завис", "elektron")
    elif any(k in low for k in ("isitish", "bino", "sinf", "deraza", "ta'mir", "quril", "sport zal", "отоплен", "здани")):
        category = "infratuzilma"
        kw_hints = ("isitish", "bino", "sinf", "deraza", "ta'mir", "quril", "sport zal", "отоплен")
    else:
        category = "boshqa"
        kw_hints = ()

    pos_hits = sum(
        1
        for k in (
            "rahmat", "xursand", "yaxshi", "zamonaviy", "qulay",
            "motivatsiya", "o'z vaqtida", "спасибо", "отлично", "хорошо",
        )
        if k in low
    )
    neg_hits = sum(
        1
        for k in (
            "pora", "korrup", "majburiy", "noqonuniy", "yetishmay", "етишмай",
            "kechik", "ishlamay", "qotib", "zavis", "завис", "xato", "singan",
            "norozilik", "qimmat", "қиммат", "past", "muammo", "проблем",
            "срочно", "zudlik", "sovuq", "холод",
        )
        if k in low
    )

    if neg_hits > pos_hits:
        sentiment = "negative"
    elif pos_hits > neg_hits:
        sentiment = "positive"
    else:
        sentiment = "neutral"

    high_triggers = (
        "pora", "korrup", "majburiy pul", "noqonuniy pul", "zudlik", "срочно",
        "isitish", "ommaviy", "norozilik", "tekshir", "завис", "дедлайн", "взятк",
    )
    if category == "korrupsiya" or any(k in low for k in high_triggers):
        urgency = "high"
    elif sentiment == "negative":
        urgency = "medium"
    else:
        urgency = "low"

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
    evidence_quote = _extract_evidence_quote(text, kw_hints)
    confidence = 0.72 if (neg_hits + pos_hits) >= 2 else 0.62

    validated = CommentAnalysis(
        sentiment=sentiment,  # type: ignore[arg-type]
        urgency=urgency,  # type: ignore[arg-type]
        category=category,  # type: ignore[arg-type]
        region=region,
        summary_uz=summary_uz,
        evidence_quote=evidence_quote,
        confidence=confidence,
    )
    out = validated.model_dump()
    out.update(
        {
            "analysis_source": "fallback",
            "model_name": "fallback-rules",
            "prompt_version": prompt_version,
            "latency_ms": round(latency_ms, 2),
        }
    )
    return out


def analyze_comment(
    text: str,
    content_title: str = "",
    use_ollama: bool = True,
    prompt_version: Optional[str] = None,
    vram_profile: Optional[str] = None,
) -> Dict[str, Any]:
    """Analyze a single comment sequentially with Ollama (cold-start 120s timeout, VRAM auto-tuning, retry/backoff + Pydantic v2)."""
    t0 = time.perf_counter()
    truncated_text = _truncate_comment(text)
    system_prompt, active_prompt_version = load_system_prompt(prompt_version)

    if not use_ollama:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _runtime_state["last_latency_ms"] = round(elapsed_ms, 2)
        result = _fallback_analyze(truncated_text, active_prompt_version, elapsed_ms)
        log_event(
            logger,
            "Comment analyzed via fallback",
            model=result["model_name"],
            prompt_version=active_prompt_version,
            analysis_source="fallback",
            latency_ms=result["latency_ms"],
            sentiment=result["sentiment"],
            urgency=result["urgency"],
            category=result["category"],
            confidence=result["confidence"],
        )
        return result

    user_content = (
        f"Mavzu: {content_title[:160]}\nIzoh: {truncated_text}"
        if content_title
        else f"Izoh: {truncated_text}"
    )

    options, active_profile = build_ollama_options(vram_profile)
    timeout_cfg = httpx.Timeout(
        connect=float(settings.ollama_connect_timeout),
        read=float(settings.ollama_timeout),
        write=15.0,
        pool=10.0,
    )

    url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
    last_error: Optional[Exception] = None
    max_attempts = max(1, settings.ollama_retries + 1)

    for attempt in range(1, max_attempts + 1):
        payload = {
            "model": settings.ollama_model,
            "stream": False,
            "format": CommentAnalysis.model_json_schema(),
            "options": options,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        try:
            with httpx.Client(timeout=timeout_cfg) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                raw_content = resp.json().get("message", {}).get("content", "")
                parsed = _extract_json_block(raw_content)

                if not parsed.get("region"):
                    parsed["region"] = _detect_region(truncated_text)
                # Verbatim grounding guardrail: ensure evidence_quote exists in original comment
                raw_quote = str(parsed.get("evidence_quote") or "").strip()
                norm_text = " ".join(truncated_text.lower().split())
                norm_quote = " ".join(raw_quote.lower().split())
                if not norm_quote or len(norm_quote) < 6 or norm_quote not in norm_text:
                    parsed["evidence_quote"] = _extract_evidence_quote(truncated_text, ())

                validated = CommentAnalysis.model_validate(parsed)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                gpu_proc = get_ollama_gpu_processor()
                _runtime_state["last_latency_ms"] = round(elapsed_ms, 2)

                # 4 GB VRAM auto-tuning guard: step down num_ctx if CPU spillover detected
                if "cpu" in gpu_proc.lower() and active_profile != "safe_min":
                    next_profile = _PROFILE_STEP_DOWN[active_profile]
                    _runtime_state["active_vram_profile"] = next_profile
                    log_event(
                        logger,
                        "CPU spillover detected on 4 GB VRAM; stepping down VRAM profile",
                        level="warning",
                        previous_profile=active_profile,
                        new_profile=next_profile,
                        gpu_processor=gpu_proc,
                    )

                out = validated.model_dump()
                out.update(
                    {
                        "analysis_source": "ollama",
                        "model_name": settings.ollama_model,
                        "prompt_version": active_prompt_version,
                        "latency_ms": round(elapsed_ms, 2),
                        "gpu_processor": gpu_proc,
                        "vram_profile": active_profile,
                    }
                )
                log_event(
                    logger,
                    "Comment analyzed via Ollama",
                    model=settings.ollama_model,
                    prompt_version=active_prompt_version,
                    vram_profile=active_profile,
                    analysis_source="ollama",
                    latency_ms=out["latency_ms"],
                    gpu_processor=gpu_proc,
                    sentiment=out["sentiment"],
                    urgency=out["urgency"],
                    category=out["category"],
                    confidence=out["confidence"],
                )
                return out
        except (httpx.HTTPError, json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = exc
            # If max_vram failed (e.g. batch 512 / ctx 4096 timeout or OOM), step down to balanced
            if active_profile == "max_vram":
                active_profile = "balanced"
                options, active_profile = build_ollama_options("balanced")
                _runtime_state["active_vram_profile"] = "balanced"
                log_event(
                    logger,
                    "max_vram profile failed; auto-stepping down to balanced (2048/256)",
                    level="warning",
                    error=str(exc),
                )
            if attempt < max_attempts:
                backoff = 0.5 * attempt
                log_event(
                    logger,
                    "Ollama attempt failed, retrying with backoff",
                    level="warning",
                    attempt=attempt,
                    backoff_sec=backoff,
                    vram_profile=active_profile,
                    error=str(exc),
                )
                time.sleep(backoff)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _runtime_state["last_latency_ms"] = round(elapsed_ms, 2)
    log_event(
        logger,
        "Ollama failed after retries; switching to fallback",
        level="warning",
        model=settings.ollama_model,
        vram_profile=active_profile,
        error=str(last_error),
        latency_ms=round(elapsed_ms, 2),
    )
    return _fallback_analyze(truncated_text, active_prompt_version, elapsed_ms)


def _process_comment_batch(
    comments: List[Dict[str, Any]],
    prompt_version: Optional[str] = None,
    vram_profile: Optional[str] = None,
) -> Dict[str, Any]:
    status = check_ollama_status()
    ollama_ready = bool(status.get("available") and status.get("model_ready"))
    active_prompt = prompt_version or settings.prompt_version

    if not ollama_ready:
        log_event(
            logger,
            "Ollama model not ready; running sequential batch in fallback mode",
            level="warning",
            configured_model=settings.ollama_model,
            gpu_processor=status.get("gpu_processor"),
            error=status.get("error"),
        )

    processed = 0
    ollama_count = 0
    fallback_count = 0
    latencies: List[float] = []
    analyzed_items: List[Dict[str, Any]] = []

    for item in comments:
        result = analyze_comment(
            item["text"],
            content_title=item.get("content_title", ""),
            use_ollama=ollama_ready,
            prompt_version=active_prompt,
            vram_profile=vram_profile,
        )
        update_comment_analysis(
            comment_id=item["id"],
            sentiment=result["sentiment"],
            urgency=result["urgency"],
            category=result["category"],
            region=result["region"],
            summary_uz=result["summary_uz"],
            analysis_source=result.get("analysis_source", "ollama"),
            evidence_quote=result.get("evidence_quote"),
            confidence=result.get("confidence"),
            model_name=result.get("model_name"),
            prompt_version=result.get("prompt_version"),
            latency_ms=result.get("latency_ms"),
        )
        processed += 1
        latencies.append(float(result.get("latency_ms", 0.0)))
        analyzed_items.append({"comment_id": item["id"], **result})
        if result.get("analysis_source") == "ollama":
            ollama_count += 1
        else:
            fallback_count += 1

    avg_latency_ms = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    alert_summary = dispatch_high_urgency_alerts(analyzed_items)
    summary = {
        "processed": processed,
        "ollama_analyzed": ollama_count,
        "fallback_analyzed": fallback_count,
        "avg_latency_ms": avg_latency_ms,
        "last_latency_ms": _runtime_state["last_latency_ms"],
        "gpu_processor": get_ollama_gpu_processor(),
        "vram_profile": _runtime_state["active_vram_profile"],
        "prompt_version": active_prompt,
        "alerts": alert_summary,
    }
    log_event(logger, "Batch analysis completed", **summary)
    return summary


def analyze_pending_comments(
    limit: int = 50,
    prompt_version: Optional[str] = None,
    vram_profile: Optional[str] = None,
) -> Dict[str, Any]:
    """Process unanalyzed comments (is_analyzed=0) sequentially (concurrency=1) and update SQLite."""
    init_db()
    pending = get_unanalyzed_comments(limit=limit)
    return _process_comment_batch(pending, prompt_version=prompt_version, vram_profile=vram_profile)


def reanalyze_comments(
    mode: str = "fallback",
    limit: int = 100,
    prompt_version: Optional[str] = None,
    vram_profile: Optional[str] = None,
) -> Dict[str, Any]:
    """Safely reanalyze fallback or outdated-prompt comments in SQLite sequentially (concurrency=1)."""
    init_db()
    active_prompt = prompt_version or settings.prompt_version
    targets = get_comments_for_reanalysis(
        mode=mode,
        target_prompt_version=active_prompt,
        limit=limit,
    )
    return _process_comment_batch(targets, prompt_version=active_prompt, vram_profile=vram_profile)


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Ollama AI Analyzer & Safe Reanalysis CLI")
    parser.add_argument(
        "--reanalyze",
        choices=["fallback", "outdated_prompt", "all"],
        default=None,
        help="Reanalyze existing DB records sequentially without deleting rows.",
    )
    parser.add_argument("--limit", type=int, default=50, help="Max comments to process.")
    parser.add_argument("--prompt-version", default=None, help="Prompt version (e.g. sentiment_v2).")
    parser.add_argument(
        "--vram-profile",
        choices=["balanced", "max_vram", "safe_min"],
        default=None,
        help="4 GB VRAM profile.",
    )
    args = parser.parse_args()

    print("Ollama status:", check_ollama_status())
    if args.reanalyze:
        print(
            f"Reanalyzing ({args.reanalyze}) ->",
            reanalyze_comments(
                mode=args.reanalyze,
                limit=args.limit,
                prompt_version=args.prompt_version,
                vram_profile=args.vram_profile,
            ),
        )
    else:
        print(
            "Pending analysis ->",
            analyze_pending_comments(
                limit=args.limit,
                prompt_version=args.prompt_version,
                vram_profile=args.vram_profile,
            ),
        )


if __name__ == "__main__":
    _cli()
