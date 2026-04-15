from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from numpy import log2


# ---------------------------------------------------------------------------
# Retrieval metrics (BEIR-aligned)
# ---------------------------------------------------------------------------

def ndcg_at_k(retrieved: list[int], relevant: set[int], k: int = 10) -> float:
    """Normalized Discounted Cumulative Gain at k."""
    # Deduplicate while preserving order — duplicates should not inflate DCG.
    seen: set[int] = set()
    deduped: list[int] = []
    for doc_id in retrieved:
        if doc_id not in seen:
            seen.add(doc_id)
            deduped.append(doc_id)
    cutoff = min(k, len(deduped))
    dcg = sum(
        1.0 / log2(i + 2)
        for i in range(cutoff)
        if deduped[i] in relevant
    )
    ideal_cutoff = min(k, len(relevant))
    idcg = sum(1.0 / log2(i + 2) for i in range(ideal_cutoff))
    if idcg == 0:
        return 0.0
    return float(dcg / idcg)


def recall_at_k(retrieved: list[int], relevant: set[int], k: int = 10) -> float:
    """Fraction of relevant documents found in the top-k results."""
    if not relevant:
        return 0.0
    hits = len(set(retrieved[:k]) & relevant)
    return hits / len(relevant)


def mrr_at_k(retrieved: list[int], relevant: set[int], k: int = 10) -> float:
    """Mean Reciprocal Rank at k (reciprocal rank of the first relevant hit)."""
    for i, doc_id in enumerate(retrieved[:k]):
        if doc_id in relevant:
            return 1.0 / (i + 1)
    return 0.0


def precision_at_k(retrieved: list[int], relevant: set[int], k: int = 10) -> float:
    """Precision at k."""
    hits = len(set(retrieved[:k]) & relevant)
    return hits / k


def compute_all_metrics(
    retrieved: list[int], relevant: set[int], k: int = 10
) -> dict[str, float]:
    """Compute all retrieval metrics at once."""
    return {
        "ndcg": ndcg_at_k(retrieved, relevant, k),
        "recall": recall_at_k(retrieved, relevant, k),
        "mrr": mrr_at_k(retrieved, relevant, k),
        "precision": precision_at_k(retrieved, relevant, k),
    }


# ---------------------------------------------------------------------------
# Reliability metrics (LLM-specific)
# ---------------------------------------------------------------------------

@dataclass
class ReliabilityMetrics:
    json_parse_success: bool
    schema_compliant: bool          # parsed AND is a list of ints
    hallucinated_ids: list[int] = field(default_factory=list)
    duplicate_ids: list[int] = field(default_factory=list)
    result_count: int = 0
    expected_count: int = 10


def parse_llm_response(raw_response: str) -> list[int] | None:
    """Extract a JSON array of ints from a potentially messy LLM response.

    Handles:
    - Clean JSON arrays: [1, 2, 3]
    - Markdown fencing: ```json\\n[1, 2, 3]\\n```
    - Wrapped objects: {"results": [1, 2, 3]}
    - Leading/trailing prose around JSON
    """
    text = raw_response.strip()

    # Strip markdown fencing if present
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fenced:
        text = fenced.group(1).strip()

    # Try direct parse
    parsed = _try_parse_json(text)
    if parsed is not None:
        return _extract_int_list(parsed)

    # Try to find a JSON array in the text
    match = re.search(r"\[[\s\S]*?\]", text)
    if match:
        parsed = _try_parse_json(match.group(0))
        if parsed is not None:
            return _extract_int_list(parsed)

    # Try to find a JSON object in the text
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        parsed = _try_parse_json(match.group(0))
        if parsed is not None:
            return _extract_int_list(parsed)

    return None


def _try_parse_json(text: str) -> object | None:
    """Attempt JSON parse, return None on failure."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None


def _extract_int_list(parsed: object) -> list[int] | None:
    """Given a parsed JSON value, try to pull out a list[int]."""
    if isinstance(parsed, list):
        try:
            return [int(x) for x in parsed]
        except (TypeError, ValueError):
            return None

    if isinstance(parsed, dict):
        # Look for a list value (try "results" first, then any list)
        if "results" in parsed and isinstance(parsed["results"], list):
            try:
                return [int(x) for x in parsed["results"]]
            except (TypeError, ValueError):
                return None
        for value in parsed.values():
            if isinstance(value, list):
                try:
                    return [int(x) for x in value]
                except (TypeError, ValueError):
                    continue

    return None


def evaluate_reliability(
    raw_response: str,
    valid_id_range: tuple[int, int],
    expected_k: int = 10,
) -> ReliabilityMetrics:
    """Evaluate an LLM response for parsing success, schema compliance,
    hallucinated IDs, and duplicates."""
    ids = parse_llm_response(raw_response)

    if ids is None:
        return ReliabilityMetrics(
            json_parse_success=False,
            schema_compliant=False,
            expected_count=expected_k,
        )

    lo, hi = valid_id_range
    hallucinated = [doc_id for doc_id in ids if not (lo <= doc_id <= hi)]

    seen: set[int] = set()
    duplicates: list[int] = []
    for doc_id in ids:
        if doc_id in seen:
            duplicates.append(doc_id)
        seen.add(doc_id)

    return ReliabilityMetrics(
        json_parse_success=True,
        schema_compliant=True,
        hallucinated_ids=hallucinated,
        duplicate_ids=duplicates,
        result_count=len(ids),
        expected_count=expected_k,
    )


def aggregate_reliability(
    metrics_list: list[ReliabilityMetrics],
) -> dict[str, float]:
    """Aggregate reliability metrics across multiple queries."""
    n = len(metrics_list)
    if n == 0:
        return {
            "json_parse_rate": 0.0,
            "schema_compliance_rate": 0.0,
            "hallucination_rate": 0.0,
            "duplication_rate": 0.0,
            "avg_result_count": 0.0,
        }

    json_parse_rate = sum(m.json_parse_success for m in metrics_list) / n
    schema_compliance_rate = sum(m.schema_compliant for m in metrics_list) / n

    total_ids = sum(m.result_count for m in metrics_list)
    total_hallucinated = sum(len(m.hallucinated_ids) for m in metrics_list)
    hallucination_rate = total_hallucinated / total_ids if total_ids > 0 else 0.0

    duplication_rate = sum(
        1 for m in metrics_list if len(m.duplicate_ids) > 0
    ) / n

    avg_result_count = sum(m.result_count for m in metrics_list) / n

    return {
        "json_parse_rate": json_parse_rate,
        "schema_compliance_rate": schema_compliance_rate,
        "hallucination_rate": hallucination_rate,
        "duplication_rate": duplication_rate,
        "avg_result_count": avg_result_count,
    }
