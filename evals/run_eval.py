"""Sequential (concurrency=1) Evaluation Harness with prompt-version and 4 GB VRAM profile benchmarking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from analyzer.ollama_client import (
    analyze_comment,
    build_ollama_options,
    check_ollama_status,
    get_ollama_gpu_processor,
    is_full_gpu,
)
from config import BASE_DIR, settings
from utils.logger import get_logger, log_event

logger = get_logger("social_listening.evals")

GOLDEN_DATASET_PATH = BASE_DIR / "evals" / "golden_dataset.json"


def run_evaluation(
    dataset_path: Path = GOLDEN_DATASET_PATH,
    prompt_version: Optional[str] = None,
    vram_profile: Optional[str] = None,
) -> Dict[str, Any]:
    """Run sequential evaluation over the 12-item golden dataset and print an accuracy + FAIL diagnostic table."""
    items: List[Dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    active_prompt = (prompt_version or settings.prompt_version).strip()
    options, active_profile = build_ollama_options(vram_profile or settings.ollama_num_ctx_profile)

    ollama_status = check_ollama_status()
    use_ollama = bool(ollama_status.get("available") and ollama_status.get("model_ready"))

    print("\n" + "=" * 102)
    print("SOCIAL LISTENING — GENERATIVE AI EVALUATION HARNESS (Google paths/1282)")
    print("=" * 102)
    print(f"Model           : {settings.ollama_model} | Profile: {active_profile} | Options: {options}")
    print(f"Prompt version  : {active_prompt} | Concurrency: 1 | Max chars: {settings.max_comment_chars}")
    print(f"Ollama status   : {ollama_status.get('status')} | Initial GPU processor: {ollama_status.get('gpu_processor')}")

    if not use_ollama:
        print(
            f"\n[OGOHLANTIRISH] Real Ollama modeli ('{settings.ollama_model}') tayyor emas!\n"
            f"  Sabab: {ollama_status.get('error')}\n"
            f"  Yuklab olish: ollama pull {settings.ollama_model}\n"
            f"  Hozirgi baholash ZAXIRA (fallback) rejimida bajarilmoqda.\n"
        )

    header = f"{'ID':<8} {'Source':<9} {'Sentiment':<18} {'Urgency':<15} {'Category':<32} {'Conf':<6} {'ms':>7}"
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    total = len(items)
    sent_ok = 0
    urg_ok = 0
    cat_ok = 0
    fallback_used = 0
    latencies: List[float] = []
    failures: List[Dict[str, Any]] = []

    for row in items:
        expected = row["expected"]
        pred = analyze_comment(
            row["text"][: settings.max_comment_chars],
            use_ollama=use_ollama,
            prompt_version=active_prompt,
            vram_profile=active_profile,
        )

        s_match = pred["sentiment"] == expected["sentiment"]
        u_match = pred["urgency"] == expected["urgency"]
        c_match = pred["category"] == expected["category"]

        sent_ok += int(s_match)
        urg_ok += int(u_match)
        cat_ok += int(c_match)
        if pred.get("analysis_source") != "ollama":
            fallback_used += 1
        latencies.append(float(pred.get("latency_ms", 0.0)))

        if not (s_match and u_match and c_match):
            diffs = []
            if not s_match:
                diffs.append(f"sentiment: expected={expected['sentiment']} vs pred={pred['sentiment']}")
            if not u_match:
                diffs.append(f"urgency: expected={expected['urgency']} vs pred={pred['urgency']}")
            if not c_match:
                diffs.append(f"category: expected={expected['category']} vs pred={pred['category']}")
            failures.append(
                {
                    "id": row["id"],
                    "diffs": "; ".join(diffs),
                    "evidence_quote": pred.get("evidence_quote", ""),
                    "confidence": pred.get("confidence", 0.0),
                }
            )

        s_str = f"{pred['sentiment']} ({'OK' if s_match else expected['sentiment']})"
        u_str = f"{pred['urgency']} ({'OK' if u_match else expected['urgency']})"
        c_str = f"{pred['category']} ({'OK' if c_match else expected['category']})"
        print(
            f"{row['id']:<8} {pred.get('analysis_source', 'fallback'):<9} "
            f"{s_str:<18} {u_str:<15} {c_str:<32} {pred.get('confidence', 0.0):<6.2f} {pred.get('latency_ms', 0.0):>7.1f}"
        )

    sent_acc = round((sent_ok / total) * 100.0, 2) if total else 0.0
    urg_acc = round((urg_ok / total) * 100.0, 2) if total else 0.0
    cat_acc = round((cat_ok / total) * 100.0, 2) if total else 0.0
    avg_lat = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    final_gpu = get_ollama_gpu_processor()

    print("-" * len(header))
    print(f"Jami namunalar     : {total}")
    print(f"sentiment_accuracy : {sent_acc:.2f}% ({sent_ok}/{total})")
    print(f"urgency_accuracy   : {urg_acc:.2f}% ({urg_ok}/{total})")
    print(f"category_accuracy  : {cat_acc:.2f}% ({cat_ok}/{total})")
    print(f"avg_latency_ms     : {avg_lat:.2f} ms")
    print(f"fallback_used      : {fallback_used}/{total}")
    print(f"GPU processor (ps) : {final_gpu}")

    if failures:
        print("\nFAIL TAFSILOTLARI (expected vs predicted + evidence_quote):")
        for f in failures:
            print(f"  - {f['id']} [conf={f['confidence']:.2f}]: {f['diffs']}")
            print(f"      quote: \"{f['evidence_quote']}\"")
    else:
        print("\nBarcha 12/12 namuna xatosiz o'tdi!")

    # 4 GB VRAM Guard recommendation for max_vram
    vram_recommendation = "ok"
    if active_profile == "max_vram" and (fallback_used > 0 or (use_ollama and not is_full_gpu(final_gpu))):
        vram_recommendation = "fallback_to_balanced_2048"
        msg = (
            f"4 GB VRAM GUARD: max_vram (4096) profilida fallback={fallback_used} yoki "
            f"GPU={final_gpu} (< 100% GPU). Avtomatik `balanced` (num_ctx=2048, num_batch=256) profiliga qaytish tavsiya etiladi."
        )
        print(f"\n[VRAM GUARD] {msg}")
        log_event(logger, msg, level="warning", vram_profile=active_profile, gpu_processor=final_gpu, fallback_used=fallback_used)

    print("=" * 102 + "\n")

    metrics = {
        "total": total,
        "sentiment_accuracy": sent_acc,
        "urgency_accuracy": urg_acc,
        "category_accuracy": cat_acc,
        "avg_latency_ms": avg_lat,
        "fallback_used": fallback_used,
        "model": settings.ollama_model if use_ollama else "fallback-rules",
        "prompt_version": active_prompt,
        "vram_profile": active_profile,
        "gpu_processor": final_gpu,
        "vram_recommendation": vram_recommendation,
        "failures": failures,
    }
    log_event(logger, "Evaluation harness completed", **{k: v for k, v in metrics.items() if k != "failures"})
    return metrics


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run Social Listening AI Evaluation Harness")
    parser.add_argument(
        "--prompt-version",
        default=None,
        help="Prompt version from analyzer/prompts/ (e.g. sentiment_v1, sentiment_v2).",
    )
    parser.add_argument(
        "--vram-profile",
        choices=["balanced", "max_vram", "safe_min"],
        default=None,
        help="4 GB VRAM profile: balanced (2048/256), max_vram (4096/512), safe_min (1024/128).",
    )
    args = parser.parse_args()
    run_evaluation(prompt_version=args.prompt_version, vram_profile=args.vram_profile)


if __name__ == "__main__":
    _cli()
