"""Lightweight Issue Clustering Engine grouping semantically similar education complaints without mutating raw comments."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Set, Tuple

from database import get_connection
from utils.logger import get_logger, log_event

logger = get_logger("social_listening.clustering")

# Multilingual stop words (Uzbek Latin/Cyrillic + Russian)
STOP_WORDS = {
    "va", "ham", "uchun", "bilan", "bu", "esa", "juda", "har", "bir", "bo'yicha",
    "bo'ldi", "bilan", "bor", "yo'q", "kerak", "deb", "emas", "ekan", "viloyati",
    "tumani", "shahrida", "maktabda", "maktab", "tizimi", "holati", "muammo",
    "shikoyat", "murojaat", "bildirildi", "so'ralmoqda", "sababli", "yuzasidan",
    "для", "что", "как", "это", "при", "или", "все", "уже", "нет", "очень",
    "ва", "ҳам", "учун", "билан", "бу", "жуда", "бир", "бўйича",
}

# Semantic concept stems to unify synonyms across Latin/Cyrillic/Russian
CONCEPT_MAP: List[Tuple[str, Tuple[str, ...]]] = [
    ("isitish_sovuq", ("isitish", "sovuq", "qozon", "kurtka", "отоплен", "холод", "иситиш", "совуқ")),
    ("pora_pul_yigish", ("pora", "pul yig", "majburiy pul", "noqonuniy pul", "korrup", "взят", "корруп", "побор")),
    ("darslik_yetishmaslik", ("darslik", "kitob", "дарслик", "учебник", "китоб")),
    ("maosh_ustama", ("maosh", "oylik", "ustama", "yuklama", "зарплат", "надбав", "маош", "ойлик")),
    ("internet_platforma", ("emaktab", "kundalik", "internet", "platforma", "qotib", "sayt", "elektron", "интернет", "сайт")),
    ("qabul_portal_imtihon", ("qabul", "imtihon", "uzbmb", "dtm", "kvota", "kontrakt", "abituriyent", "экзамен", "вуз", "дедлайн")),
    ("bino_sinf_tamir", ("bino", "sinf xona", "ta'mir", "sport zal", "deraza", "здани", "ремонт")),
]

_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁёЎўҚқҒғҲҳ']{4,}")


def _extract_tokens(text: str) -> Set[str]:
    low = (text or "").lower()
    tokens: Set[str] = set()
    for concept, stems in CONCEPT_MAP:
        if any(st in low for st in stems):
            tokens.add(concept)
    for w in _WORD_RE.findall(low):
        if w not in STOP_WORDS:
            tokens.add(w[:7])  # lightweight stem
    return tokens


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def cluster_issues(db_path: str | None = None, similarity_threshold: float = 0.22) -> Dict[str, Any]:
    """Group negative/high-urgency analyzed comments into normalized issue clusters while keeping raw comments separate."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    recent_cutoff = (datetime.now(timezone.utc) - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%SZ")

    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT c.id, c.content_id, c.text, c.summary_uz, c.category,
                   c.sentiment, c.urgency, c.region, c.published_at,
                   ct.platform, ct.source_id
            FROM comments c
            JOIN contents ct ON ct.id = c.content_id
            WHERE c.is_analyzed = 1
              AND c.is_prefiltered = 0
              AND (c.sentiment = 'negative' OR c.urgency = 'high')
            ORDER BY c.published_at DESC, c.id DESC
            """
        ).fetchall()

        # Group within each category by semantic token similarity
        by_category: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            d = dict(r)
            d["_tokens"] = _extract_tokens(f"{d.get('summary_uz', '')} {d.get('text', '')}")
            by_category[d.get("category") or "boshqa"].append(d)

        clusters: List[Dict[str, Any]] = []
        for cat, items in by_category.items():
            cat_clusters: List[Dict[str, Any]] = []
            for item in items:
                best_cluster = None
                best_sim = 0.0
                for cl in cat_clusters:
                    sim = _jaccard(item["_tokens"], cl["tokens"])
                    if sim >= similarity_threshold and sim > best_sim:
                        best_sim = sim
                        best_cluster = cl
                if best_cluster is not None:
                    best_cluster["items"].append((item, best_sim))
                    best_cluster["tokens"] |= item["_tokens"]
                else:
                    cat_clusters.append(
                        {
                            "category": cat,
                            "tokens": set(item["_tokens"]),
                            "items": [(item, 1.0)],
                        }
                    )
            clusters.extend(cat_clusters)

        # Persist refreshed issue clusters cleanly
        conn.execute("DELETE FROM issue_comments")
        conn.execute("DELETE FROM issues")

        multi_source_clusters = 0
        emerging_clusters = 0

        for idx, cl in enumerate(clusters, start=1):
            members = cl["items"]
            cat = cl["category"]
            # Top keywords
            kw_counter: Counter[str] = Counter()
            for it, _ in members:
                for tok in it["_tokens"]:
                    kw_counter[tok] += 1
            top_kws = [k for k, _ in kw_counter.most_common(4)]
            cluster_key = f"{cat}:{'_'.join(sorted(top_kws[:2])) or idx}"

            # Distinct sources (platform + content_id) and regions
            distinct_sources = {(it["platform"], it["content_id"]) for it, _ in members}
            distinct_platforms = {it["platform"] for it, _ in members}
            distinct_regions = {it["region"] for it, _ in members if it.get("region")}
            high_cnt = sum(1 for it, _ in members if it.get("urgency") == "high")
            dates = [it["published_at"] for it, _ in members if it.get("published_at")]
            first_seen = min(dates) if dates else now_iso
            last_seen = max(dates) if dates else now_iso

            is_multi_source = 1 if (len(distinct_sources) >= 2 or len(distinct_platforms) >= 2) else 0
            is_emerging = 1 if (first_seen >= recent_cutoff and len(members) >= 1) else 0
            multi_source_clusters += is_multi_source
            emerging_clusters += is_emerging

            # Representative Uzbek title from highest-urgency or most recent member
            rep = sorted(members, key=lambda pair: (0 if pair[0].get("urgency") == "high" else 1, -pair[0]["id"]))[0][0]
            title_uz = (rep.get("summary_uz") or f"{cat} bo'yicha muammo")[:180]

            cur = conn.execute(
                """
                INSERT INTO issues (
                    cluster_key, category, title_uz, top_keywords,
                    comment_count, source_count, region_count, high_urgency_count,
                    is_emerging, is_multi_source, first_seen_at, last_seen_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"{cluster_key}_{idx}",
                    cat,
                    title_uz,
                    ", ".join(top_kws),
                    len(members),
                    len(distinct_sources),
                    len(distinct_regions),
                    high_cnt,
                    is_emerging,
                    is_multi_source,
                    first_seen,
                    last_seen,
                    now_iso,
                ),
            )
            issue_id = cur.lastrowid
            for it, sim in members:
                conn.execute(
                    "INSERT OR IGNORE INTO issue_comments (issue_id, comment_id, similarity) VALUES (?, ?, ?)",
                    (issue_id, it["id"], round(sim, 3)),
                )

    summary = {
        "total_issues": len(clusters),
        "clustered_comments": len(rows),
        "multi_source_issues": multi_source_clusters,
        "emerging_issues": emerging_clusters,
    }
    log_event(logger, "Issue clustering refreshed", **summary)
    return summary
