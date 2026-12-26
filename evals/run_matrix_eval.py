"""Phase 11-12 Evaluation Matrix: compares Prefilter OFF/ON x Batch 1/2/3 on 36-item golden dataset with real Ollama GPU."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

from analyzer.ollama_client import (
    analyze_comments_batch_llm,
    check_ollama_status,
    get_ollama_gpu_processor,
)
from analyzer.prefilter import prefilter_comment
from config import BASE_DIR, settings
from database import init_db

DATASET_PATH = BASE_DIR / "evals" / "golden_dataset_v2.json"


def _evaluate_variant(
    items: List[Dict[str, Any]],
    label: str,
    use_prefilter: bool,
    batch_size: int,
    use_cache: bool,
    use_ollama: bool,
) -> Dict[str, Any]:
    texts = [row["text"] for row in items]
    t0 = time.perf_counter()
    preds = analyze_comments_batch_llm(
        texts,
        use_ollama=use_ollama,
        prompt_version=settings.prompt_version,
        vram_profile="balanced",
        use_prefilter=use_prefilter,
        use_cache=use_cache,
        batch_size=batch_size,
    )
    total_sec = max(0.001, time.perf_counter() - t0)

    total = len(items)
    sent_ok = urg_ok = cat_ok = reg_ok = ground_ok = 0
    substantive_total = 0
    substantive_passed_to_llm = 0
    llm_saved = 0
    lats: List[float] = []

    for row, pred in zip(items, preds):
        exp = row["expected"]
        sent_ok += int(pred["sentiment"] == exp["sentiment"])
        urg_ok += int(pred["urgency"] == exp["urgency"])
        cat_ok += int(pred["category"] == exp["category"])
        reg_ok += int(pred.get("region") == exp.get("region"))

        # Grounding check: evidence_quote appears verbatim in original text
        norm_t = " ".join(row["text"].lower().split())
        norm_q = " ".join(str(pred.get("evidence_quote") or "").lower().split())
        if norm_q and norm_q in norm_t:
            ground_ok += 1

        if row["is_substantive"]:
            substantive_total += 1
            if not pred.get("is_prefiltered"):
                substantive_passed_to_llm += 1

        if pred.get("is_prefiltered") or pred.get("cache_hit"):
            llm_saved += 1
        lats.append(float(pred.get("latency_ms", 0.0)))

    sorted_lats = sorted(lats)
    p95 = sorted_lats[max(0, int(len(sorted_lats) * 0.95) - 1)] if sorted_lats else 0.0
    prefilter_recall = round((substantive_passed_to_llm / substantive_total) * 100.0, 2) if substantive_total else 100.0
    false_neg_rate = round(100.0 - prefilter_recall, 2)

    return {
        "variant": label,
        "sentiment_acc": round((sent_ok / total) * 100.0, 1),
        "urgency_acc": round((urg_ok / total) * 100.0, 1),
        "category_acc": round((cat_ok / total) * 100.0, 1),
        "region_acc": round((reg_ok / total) * 100.0, 1),
        "grounding_rate": round((ground_ok / total) * 100.0, 1),
        "prefilter_recall": prefilter_recall,
        "fn_rate": false_neg_rate,
        "avg_latency_ms": round(statistics.mean(lats), 1) if lats else 0.0,
        "p95_latency_ms": round(p95, 1),
        "total_sec": round(total_sec, 2),
        "comments_per_min": round((total / total_sec) * 60.0, 1),
        "llm_calls_saved": llm_saved,
        "gpu": get_ollama_gpu_processor(),
    }


def main() -> None:
    init_db()
    items = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    st = check_ollama_status()
    use_ollama = bool(st.get("available") and st.get("model_ready"))

    # Quick standalone prefilter recall audit on all 36 items
    substantive = [r for r in items if r["is_substantive"]]
    missed = [r["id"] for r in substantive if prefilter_comment(r["text"]) is not None]
    print(f"Standalone Prefilter Audit: {len(substantive) - len(missed)}/{len(substantive)} substantive items sent to LLM (missed={missed})")

    # Run 4 variants (cache=False for fair raw LLM batching comparison, then show cache savings on repeat)
    variants = [
        ("Prefilter OFF, batch 1", False, 1, False),
        ("Prefilter ON,  batch 1", True, 1, True),
        ("Prefilter ON,  batch 2", True, 2, False),
        ("Prefilter ON,  batch 3", True, 3, False),
    ]

    rows: List[Dict[str, Any]] = []
    for label, pf, bs, cache in variants:
        print(f"Running: {label} (ollama={use_ollama})...", flush=True)
        res = _evaluate_variant(items, label, pf, bs, cache, use_ollama)
        rows.append(res)
        print(
            f"  -> DONE {label}: Sent={res['sentiment_acc']}% Urg={res['urgency_acc']}% Cat={res['category_acc']}% "
            f"AvgMs={res['avg_latency_ms']} CPM={res['comments_per_min']} Saved={res['llm_calls_saved']}",
            flush=True,
        )

    print("\n" + "=" * 124)
    print(f"{'Variant':<24} {'Sent%':>6} {'Urg%':>6} {'Cat%':>6} {'Reg%':>6} {'Grnd%':>6} {'PFRec%':>7} {'AvgMs':>7} {'P95Ms':>7} {'CPM':>6} {'Saved':>6} {'GPU':<10}")
    print("-" * 124)
    for r in rows:
        print(
            f"{r['variant']:<24} {r['sentiment_acc']:>6.1f} {r['urgency_acc']:>6.1f} {r['category_acc']:>6.1f} "
            f"{r['region_acc']:>6.1f} {r['grounding_rate']:>6.1f} {r['prefilter_recall']:>7.1f} "
            f"{r['avg_latency_ms']:>7.1f} {r['p95_latency_ms']:>7.1f} {r['comments_per_min']:>6.1f} "
            f"{r['llm_calls_saved']:>6d} {r['gpu']:<10}"
        )
    print("=" * 124)


if __name__ == "__main__":
    main()
