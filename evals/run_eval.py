"""Sequential (concurrency=1) Evaluation Harness for Social Listening Generative AI pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from analyzer.ollama_client import (
    OLLAMA_GPU_OPTIONS,
    analyze_comment,
    check_ollama_status,
)
from config import BASE_DIR, settings
from utils.logger import get_logger, log_event

logger = get_logger("social_listening.evals")

GOLDEN_DATASET_PATH = BASE_DIR / "evals" / "golden_dataset.json"


def run_evaluation(dataset_path: Path = GOLDEN_DATASET_PATH) -> Dict[str, Any]:
    """Run sequential evaluation over the 12-item golden dataset and print an accuracy table."""
    items: List[Dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    ollama_status = check_ollama_status()
    use_ollama = bool(ollama_status.get("available") and ollama_status.get("model_ready"))

    print("\n" + "=" * 96)
    print("SOCIAL LISTENING — GENERATIVE AI EVALUATION HARNESS (Google paths/1282)")
    print("=" * 96)
    print(f"Model           : {settings.ollama_model} | Options: {OLLAMA_GPU_OPTIONS}")
    print(f"Prompt version  : {settings.prompt_version} | Concurrency: 1 | Max chars: {settings.max_comment_chars}")
    print(f"Ollama status   : {ollama_status.get('status')} | GPU processor: {ollama_status.get('gpu_processor')}")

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

    for row in items:
        expected = row["expected"]
        pred = analyze_comment(row["text"][: settings.max_comment_chars], use_ollama=use_ollama)

        s_match = pred["sentiment"] == expected["sentiment"]
        u_match = pred["urgency"] == expected["urgency"]
        c_match = pred["category"] == expected["category"]

        sent_ok += int(s_match)
        urg_ok += int(u_match)
        cat_ok += int(c_match)
        if pred.get("analysis_source") != "ollama":
            fallback_used += 1
        latencies.append(float(pred.get("latency_ms", 0.0)))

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

    print("-" * len(header))
    print(f"Jami namunalar     : {total}")
    print(f"sentiment_accuracy : {sent_acc:.2f}% ({sent_ok}/{total})")
    print(f"urgency_accuracy   : {urg_acc:.2f}% ({urg_ok}/{total})")
    print(f"category_accuracy  : {cat_acc:.2f}% ({cat_ok}/{total})")
    print(f"avg_latency_ms     : {avg_lat:.2f} ms")
    print(f"fallback_used      : {fallback_used}/{total}")
    print("=" * 96 + "\n")

    metrics = {
        "total": total,
        "sentiment_accuracy": sent_acc,
        "urgency_accuracy": urg_acc,
        "category_accuracy": cat_acc,
        "avg_latency_ms": avg_lat,
        "fallback_used": fallback_used,
        "model": settings.ollama_model if use_ollama else "fallback-rules",
        "prompt_version": settings.prompt_version,
        "gpu_processor": ollama_status.get("gpu_processor"),
    }
    log_event(logger, "Evaluation harness completed", **metrics)
    return metrics


if __name__ == "__main__":
    run_evaluation()
