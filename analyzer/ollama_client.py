"""Local Ollama AI analyzer (4 GB VRAM GPU-first) with Prefilter, AI Cache, Batch Inference (1/2/3), Pydantic v2 guardrails, and Issue Clustering."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
from pydantic import ValidationError

from analyzer.issue_clustering import cluster_issues
from analyzer.prefilter import prefilter_comment
from analyzer.schemas import BatchCommentAnalysis, CommentAnalysis, SCHEMA_VERSION
from config import BASE_DIR, settings
from database import (
    compute_text_hash,
    get_cached_analysis,
    get_comments_for_reanalysis,
    get_latest_latency_ms,
    get_unanalyzed_comments,
    init_db,
    put_cached_analysis,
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

_PROFILE_STEP_DOWN = {
    "max_vram": "balanced",
    "balanced": "safe_min",
    "safe_min": "safe_min",
}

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
        "repeat_penalty": 1.15,
        "num_predict": 280,
    }
    return options, profile_name


OLLAMA_GPU_OPTIONS: Dict[str, Any] = build_ollama_options("balanced")[0]

# Region normalization map (only matched when explicitly mentioned in text — never guessed!)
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
        proc = subprocess.run([ollama_bin, "ps"], capture_output=True, text=True, timeout=3, check=False)
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if len(lines) >= 2:
            m = re.search(r"(\d+%\s*(?:GPU|CPU)(?:/\d+%\s*(?:GPU|CPU))?)", lines[1], flags=re.IGNORECASE)
            return m.group(1) if m else "loaded"
        return "idle (no model loaded)"
    except Exception:
        return "unavailable"


def is_full_gpu(gpu_processor: str) -> bool:
    low = (gpu_processor or "").lower()
    return "100% gpu" in low and "cpu" not in low


def check_ollama_status() -> Dict[str, Any]:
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
                "schema_version": SCHEMA_VERSION,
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
            "schema_version": SCHEMA_VERSION,
            "error": str(exc),
        }


def _truncate_comment(text: str) -> str:
    cleaned = (text or "").strip()
    max_len = settings.max_comment_chars
    return cleaned if len(cleaned) <= max_len else cleaned[:max_len].rstrip()


def _extract_json_block(raw_text: str) -> Dict[str, Any]:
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
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    for sent in sentences:
        low = sent.lower()
        if any(k in low for k in keywords):
            return sent[:180].strip()
    first = sentences[0] if sentences else text.strip()
    return first[:180].strip() or text[:100].strip() or "-"


def _enforce_grounding_and_region(parsed: Dict[str, Any], original_text: str) -> Dict[str, Any]:
    """Ensure evidence_quote is verbatim from original_text and region is never hallucinated."""
    detected_region = _detect_region(original_text)
    if parsed.get("region") and detected_region is None:
        # AI must NOT guess a region that doesn't appear in the comment
        parsed["region"] = None
    elif not parsed.get("region") and detected_region is not None:
        parsed["region"] = detected_region

    raw_quote = str(parsed.get("evidence_quote") or "").strip()
    norm_text = " ".join(original_text.lower().split())
    norm_quote = " ".join(raw_quote.lower().split())
    if not norm_quote or len(norm_quote) < 4 or norm_quote not in norm_text:
        parsed["evidence_quote"] = _extract_evidence_quote(original_text, ())
    return parsed


def _fallback_analyze(text: str, prompt_version: str, latency_ms: float) -> Dict[str, Any]:
    low = text.lower()
    region = _detect_region(text)

    if any(k in low for k in ("pora", "korrup", "pul yig", "noqonuniy pul", "взятк", "корруп", "побор")):
        category, kw_hints, intent = "korrupsiya", ("pora", "korrup", "pul yig", "взятк"), "allegation"
    elif any(k in low for k in ("qabul", "imtihon", "dtm", "uzbmb", "abituriyent", "абитуриент", "экзамен", "kvota", "kontrakt", "вуз")):
        category, kw_hints, intent = "qabul_va_imtihon", ("qabul", "imtihon", "uzbmb", "kvota", "экзамен"), "complaint"
    elif any(k in low for k in ("darslik", "kitob", "дарслик", "учебник", "китоб")):
        category, kw_hints, intent = "darsliklar", ("darslik", "kitob", "дарслик", "учебник"), "complaint"
    elif any(k in low for k in ("maosh", "oylik", "ustama", "зарплат", "надбавк", "маош", "ойлик")):
        category, kw_hints, intent = "o'qituvchilar_maoshi", ("maosh", "oylik", "ustama", "зарплат"), "complaint"
    elif any(k in low for k in ("emaktab", "kundalik", "sayt", "platforma", "internet", "онлайн", "сайт", "завис", "elektron", "raqamlashtir")):
        category, kw_hints, intent = "it_tizimlar", ("emaktab", "kundalik", "internet", "platforma", "elektron"), "complaint"
    elif any(k in low for k in ("isitish", "bino", "sinf", "deraza", "ta'mir", "quril", "sport zal", "отоплен", "здани")):
        category, kw_hints, intent = "infratuzilma", ("isitish", "bino", "sinf", "ta'mir", "отоплен"), "complaint"
    else:
        category, kw_hints, intent = "boshqa", (), "other"

    pos_hits = sum(1 for k in ("rahmat", "xursand", "yaxshi", "zamonaviy", "qulay", "motivatsiya", "спасибо", "отлично") if k in low)
    neg_hits = sum(1 for k in ("pora", "korrup", "majburiy", "noqonuniy", "yetishmay", "етишмай", "kechik", "ishlamay", "qotib", "завис", "xato", "singan", "norozilik", "qimmat", "muammo", "срочно", "zudlik", "sovuq") if k in low)

    if neg_hits > pos_hits:
        sentiment = "negative"
    elif pos_hits > neg_hits:
        sentiment, intent = "positive", "praise"
    else:
        sentiment = "neutral"
        if "?" in text:
            intent = "question"

    high_triggers = ("pora", "korrup", "majburiy pul", "noqonuniy pul", "zudlik", "срочно", "isitish", "ommaviy", "norozilik", "tekshir", "завис", "дедлайн", "взятк")
    urgency = "high" if (category == "korrupsiya" or any(k in low for k in high_triggers)) else ("medium" if sentiment == "negative" else "low")

    region_prefix = f"{region}da " if region else ""
    summary_uz = f"{region_prefix}{category} yo'nalishi bo'yicha fuqarolar murojaati."
    validated = CommentAnalysis(
        sentiment=sentiment,  # type: ignore[arg-type]
        urgency=urgency,  # type: ignore[arg-type]
        category=category,  # type: ignore[arg-type]
        intent_type=intent,  # type: ignore[arg-type]
        region=region,
        summary_uz=summary_uz,
        evidence_quote=_extract_evidence_quote(text, kw_hints),
        confidence=0.72 if (neg_hits + pos_hits) >= 2 else 0.62,
    )
    out = validated.model_dump()
    out.update(
        {
            "analysis_source": "fallback",
            "model_name": "fallback-rules",
            "prompt_version": prompt_version,
            "latency_ms": round(latency_ms, 2),
            "is_prefiltered": False,
            "cache_hit": False,
        }
    )
    return out


def analyze_comment(
    text: str,
    content_title: str = "",
    use_ollama: bool = True,
    prompt_version: Optional[str] = None,
    vram_profile: Optional[str] = None,
    use_prefilter: bool = True,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Analyze a single comment: Prefilter -> AI Cache -> Ollama (GPU-first JSON Schema) -> Fallback."""
    t0 = time.perf_counter()
    truncated_text = _truncate_comment(text)
    system_prompt, active_prompt_version = load_system_prompt(prompt_version)

    # 1. Trivial Prefilter (0 ms, saves LLM call while keeping 100% complaint recall)
    if use_prefilter:
        pref = prefilter_comment(truncated_text, prompt_version=active_prompt_version)
        if pref is not None:
            return pref

    # 2. Version-safe AI Cache (content_hash + model_name + prompt_version + schema_version)
    text_hash = compute_text_hash(truncated_text)
    if use_cache and use_ollama:
        cached = get_cached_analysis(text_hash, settings.ollama_model, active_prompt_version, SCHEMA_VERSION)
        if cached:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "sentiment": cached["sentiment"],
                "urgency": cached["urgency"],
                "category": cached["category"],
                "intent_type": cached.get("intent_type") or "other",
                "region": cached.get("region"),
                "summary_uz": cached["summary_uz"],
                "evidence_quote": cached["evidence_quote"],
                "confidence": float(cached["confidence"]),
                "analysis_source": "cache",
                "model_name": cached["model_name"],
                "prompt_version": cached["prompt_version"],
                "latency_ms": round(elapsed_ms, 2),
                "is_prefiltered": False,
                "cache_hit": True,
            }

    if not use_ollama:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _runtime_state["last_latency_ms"] = round(elapsed_ms, 2)
        return _fallback_analyze(truncated_text, active_prompt_version, elapsed_ms)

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
                parsed = _enforce_grounding_and_region(_extract_json_block(raw_content), truncated_text)

                validated = CommentAnalysis.model_validate(parsed)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                gpu_proc = get_ollama_gpu_processor()
                _runtime_state["last_latency_ms"] = round(elapsed_ms, 2)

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
                        "is_prefiltered": False,
                        "cache_hit": False,
                    }
                )
                if use_cache:
                    put_cached_analysis(text_hash, settings.ollama_model, active_prompt_version, SCHEMA_VERSION, out)
                log_event(
                    logger,
                    "Comment analyzed via Ollama",
                    model=settings.ollama_model,
                    prompt_version=active_prompt_version,
                    vram_profile=active_profile,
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
            if active_profile == "max_vram":
                active_profile = "balanced"
                options, active_profile = build_ollama_options("balanced")
                _runtime_state["active_vram_profile"] = "balanced"
            if attempt < max_attempts:
                time.sleep(0.5 * attempt)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _runtime_state["last_latency_ms"] = round(elapsed_ms, 2)
    log_event(
        logger,
        "Ollama failed after retries; switching to fallback",
        level="warning",
        model=settings.ollama_model,
        error=str(last_error),
        latency_ms=round(elapsed_ms, 2),
    )
    return _fallback_analyze(truncated_text, active_prompt_version, elapsed_ms)


def analyze_comments_batch_llm(
    texts: List[str],
    use_ollama: bool = True,
    prompt_version: Optional[str] = None,
    vram_profile: Optional[str] = None,
    use_prefilter: bool = True,
    use_cache: bool = True,
    batch_size: int = 1,
) -> List[Dict[str, Any]]:
    """Analyze a list of texts with Prefilter + AI Cache + optional LLM prompt-batching (batch_size 1, 2, or 3) at concurrency=1."""
    batch_size = max(1, min(int(batch_size), 3))
    system_prompt, active_prompt_version = load_system_prompt(prompt_version)
    results: List[Optional[Dict[str, Any]]] = [None] * len(texts)
    llm_queue: List[Tuple[int, str, str]] = []

    # Pass 1: Prefilter & Cache (0 ms)
    for idx, raw_text in enumerate(texts):
        trunc = _truncate_comment(raw_text)
        if use_prefilter:
            pref = prefilter_comment(trunc, prompt_version=active_prompt_version)
            if pref is not None:
                results[idx] = pref
                continue
        t_hash = compute_text_hash(trunc)
        if use_cache and use_ollama:
            cached = get_cached_analysis(t_hash, settings.ollama_model, active_prompt_version, SCHEMA_VERSION)
            if cached:
                results[idx] = {
                    "sentiment": cached["sentiment"],
                    "urgency": cached["urgency"],
                    "category": cached["category"],
                    "intent_type": cached.get("intent_type") or "other",
                    "region": cached.get("region"),
                    "summary_uz": cached["summary_uz"],
                    "evidence_quote": cached["evidence_quote"],
                    "confidence": float(cached["confidence"]),
                    "analysis_source": "cache",
                    "model_name": cached["model_name"],
                    "prompt_version": cached["prompt_version"],
                    "latency_ms": 0.1,
                    "is_prefiltered": False,
                    "cache_hit": True,
                }
                continue
        llm_queue.append((idx, trunc, t_hash))

    # Pass 2: Sequential LLM calls (batch_size 1 or multi-item 2/3)
    if batch_size == 1 or not use_ollama:
        for idx, trunc, _ in llm_queue:
            results[idx] = analyze_comment(
                trunc,
                use_ollama=use_ollama,
                prompt_version=active_prompt_version,
                vram_profile=vram_profile,
                use_prefilter=False,
                use_cache=use_cache,
            )
        return [r for r in results if r is not None]

    options, active_profile = build_ollama_options(vram_profile)
    timeout_cfg = httpx.Timeout(
        connect=float(settings.ollama_connect_timeout),
        read=float(settings.ollama_timeout),
        write=15.0,
        pool=10.0,
    )
    url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"

    for start in range(0, len(llm_queue), batch_size):
        chunk = llm_queue[start : start + batch_size]
        if len(chunk) == 1:
            idx, trunc, _ = chunk[0]
            results[idx] = analyze_comment(
                trunc,
                use_ollama=use_ollama,
                prompt_version=active_prompt_version,
                vram_profile=active_profile,
                use_prefilter=False,
                use_cache=use_cache,
            )
            continue

        t0 = time.perf_counter()
        numbered = "\n".join(f"[{local_i}] {trunc}" for local_i, (_, trunc, _) in enumerate(chunk))
        batch_options = {**options, "num_predict": 260 * len(chunk)}
        batch_prompt = (
            f"Quyidagi {len(chunk)} ta izohning har birini alohida tahlil qil. "
            f"Faqat `{{\"results\": [...]}}` JSON obyektini qaytar, har elementda `item_index` (0..{len(chunk)-1}), "
            f"`sentiment`, `urgency`, `category`, `intent_type`, `region`, `summary_uz`, `evidence_quote`, `confidence` bo'lsin:\n\n{numbered}"
        )
        payload = {
            "model": settings.ollama_model,
            "stream": False,
            "format": "json",
            "options": batch_options,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": batch_prompt},
            ],
        }
        try:
            with httpx.Client(timeout=timeout_cfg) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                raw_content = resp.json().get("message", {}).get("content", "")
                parsed_batch = BatchCommentAnalysis.model_validate(_extract_json_block(raw_content))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                per_item_ms = round(elapsed_ms / len(chunk), 2)
                _runtime_state["last_latency_ms"] = per_item_ms
                gpu_proc = get_ollama_gpu_processor()

                by_local = {item.item_index: item for item in parsed_batch.results}
                for local_i, (orig_idx, trunc, t_hash) in enumerate(chunk):
                    item_obj = by_local.get(local_i)
                    if item_obj is None:
                        results[orig_idx] = analyze_comment(
                            trunc,
                            use_ollama=use_ollama,
                            prompt_version=active_prompt_version,
                            vram_profile=active_profile,
                            use_prefilter=False,
                            use_cache=use_cache,
                        )
                        continue
                    item_dict = _enforce_grounding_and_region(item_obj.model_dump(), trunc)
                    validated = CommentAnalysis.model_validate(item_dict)
                    out = validated.model_dump()
                    out.update(
                        {
                            "analysis_source": "ollama",
                            "model_name": settings.ollama_model,
                            "prompt_version": active_prompt_version,
                            "latency_ms": per_item_ms,
                            "gpu_processor": gpu_proc,
                            "vram_profile": active_profile,
                            "is_prefiltered": False,
                            "cache_hit": False,
                        }
                    )
                    if use_cache:
                        put_cached_analysis(t_hash, settings.ollama_model, active_prompt_version, SCHEMA_VERSION, out)
                    results[orig_idx] = out
        except Exception as exc:
            log_event(logger, "Batch LLM call failed; falling back to single-item inference", level="warning", error=str(exc))
            for orig_idx, trunc, _ in chunk:
                results[orig_idx] = analyze_comment(
                    trunc,
                    use_ollama=use_ollama,
                    prompt_version=active_prompt_version,
                    vram_profile=active_profile,
                    use_prefilter=False,
                    use_cache=use_cache,
                )

    return [r for r in results if r is not None]


def _process_comment_batch(
    comments: List[Dict[str, Any]],
    prompt_version: Optional[str] = None,
    vram_profile: Optional[str] = None,
    use_prefilter: bool = True,
    use_cache: bool = True,
    batch_size: int = 1,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    status = check_ollama_status()
    ollama_ready = bool(status.get("available") and status.get("model_ready"))
    active_prompt = prompt_version or settings.prompt_version

    processed = 0
    ollama_count = 0
    prefilter_count = 0
    cache_count = 0
    fallback_count = 0
    latencies: List[float] = []
    analyzed_items: List[Dict[str, Any]] = []
    t_batch0 = time.perf_counter()

    # Stream-save chunk by chunk (every 1 comment when batch_size=1) so Dashboard sees live updates immediately
    chunk_step = max(1, min(int(batch_size), 3))
    for start in range(0, len(comments), chunk_step):
        sub_comments = comments[start : start + chunk_step]
        sub_texts = [item["text"] for item in sub_comments]
        sub_results = analyze_comments_batch_llm(
            sub_texts,
            use_ollama=ollama_ready,
            prompt_version=active_prompt,
            vram_profile=vram_profile,
            use_prefilter=use_prefilter,
            use_cache=use_cache,
            batch_size=chunk_step,
        )

        for item, result in zip(sub_comments, sub_results):
            update_comment_analysis(
                comment_id=item["id"],
                sentiment=result["sentiment"],
                urgency=result["urgency"],
                category=result["category"],
                intent_type=result.get("intent_type"),
                region=result["region"],
                summary_uz=result["summary_uz"],
                analysis_source=result.get("analysis_source", "ollama"),
                evidence_quote=result.get("evidence_quote"),
                confidence=result.get("confidence"),
                model_name=result.get("model_name"),
                prompt_version=result.get("prompt_version"),
                latency_ms=result.get("latency_ms"),
                is_prefiltered=bool(result.get("is_prefiltered", False)),
                cache_hit=bool(result.get("cache_hit", False)),
            )
            processed += 1
            src = result.get("analysis_source", "ollama")
            if src == "ollama":
                ollama_count += 1
                latencies.append(float(result.get("latency_ms", 0.0)))
            elif src in ("prefilter", "skipped_trivial"):
                prefilter_count += 1
            elif src == "cache":
                cache_count += 1
            else:
                fallback_count += 1

            analyzed_items.append({"comment_id": item["id"], **result})
            if progress_callback:
                elapsed = max(0.01, time.perf_counter() - t_batch0)
                progress_callback(
                    {
                        "current_ai_task": f"Izoh #{item['id']} -> {result['sentiment']}/{result['urgency']} ({src})",
                        "analyzed_so_far": processed,
                        "analysis_speed_cpm": round((processed / elapsed) * 60.0, 1),
                    }
                )

    total_sec = max(0.01, time.perf_counter() - t_batch0)
    avg_latency_ms = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    alert_summary = dispatch_high_urgency_alerts(analyzed_items)
    cluster_summary = cluster_issues() if processed > 0 else None

    summary = {
        "processed": processed,
        "ollama_analyzed": ollama_count,
        "prefiltered": prefilter_count,
        "cache_hits": cache_count,
        "llm_calls_saved": prefilter_count + cache_count,
        "fallback_analyzed": fallback_count,
        "avg_latency_ms": avg_latency_ms,
        "last_latency_ms": _runtime_state["last_latency_ms"],
        "analysis_speed_cpm": round((processed / total_sec) * 60.0, 1) if processed else 0.0,
        "gpu_processor": get_ollama_gpu_processor(),
        "vram_profile": _runtime_state["active_vram_profile"],
        "prompt_version": active_prompt,
        "schema_version": SCHEMA_VERSION,
        "alerts": alert_summary,
        "issues": cluster_summary,
    }
    log_event(logger, "Batch analysis completed", **{k: v for k, v in summary.items() if k not in ("alerts", "issues")})
    return summary


def analyze_pending_comments(
    limit: int = 50,
    prompt_version: Optional[str] = None,
    vram_profile: Optional[str] = None,
    use_prefilter: bool = True,
    use_cache: bool = True,
    batch_size: int = 1,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    init_db()
    pending = get_unanalyzed_comments(limit=limit)
    return _process_comment_batch(
        pending,
        prompt_version=prompt_version,
        vram_profile=vram_profile,
        use_prefilter=use_prefilter,
        use_cache=use_cache,
        batch_size=batch_size,
        progress_callback=progress_callback,
    )


def reanalyze_comments(
    mode: str = "fallback",
    limit: int = 100,
    prompt_version: Optional[str] = None,
    vram_profile: Optional[str] = None,
    use_prefilter: bool = True,
    use_cache: bool = False,
) -> Dict[str, Any]:
    init_db()
    active_prompt = prompt_version or settings.prompt_version
    targets = get_comments_for_reanalysis(mode=mode, target_prompt_version=active_prompt, limit=limit)
    return _process_comment_batch(
        targets,
        prompt_version=active_prompt,
        vram_profile=vram_profile,
        use_prefilter=use_prefilter,
        use_cache=use_cache,
    )


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Ollama AI Analyzer & Safe Reanalysis CLI")
    parser.add_argument("--reanalyze", choices=["fallback", "outdated_prompt", "all"], default=None)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--prompt-version", default=None)
    parser.add_argument("--vram-profile", choices=["balanced", "max_vram", "safe_min"], default=None)
    parser.add_argument("--batch-size", type=int, choices=[1, 2, 3], default=1)
    args = parser.parse_args()

    print("Ollama status:", check_ollama_status())
    if args.reanalyze:
        print(
            f"Reanalyzing ({args.reanalyze}) ->",
            reanalyze_comments(mode=args.reanalyze, limit=args.limit, prompt_version=args.prompt_version, vram_profile=args.vram_profile),
        )
    else:
        print(
            "Pending analysis ->",
            analyze_pending_comments(limit=args.limit, prompt_version=args.prompt_version, vram_profile=args.vram_profile, batch_size=args.batch_size),
        )


if __name__ == "__main__":
    _cli()
