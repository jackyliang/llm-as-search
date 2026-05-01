"""Experiment 2: Position bias measurement for LLM-as-search.

Measures how the placement of relevant documents within the context window
affects retrieval quality. Tests the "lost in the middle" hypothesis by
placing relevant documents at the start, middle, and end of the document list
and comparing NDCG@10 across placements.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from statistics import mean

from evals.dataset import Dataset, Query, shuffle_with_placement
from src.config import ModelConfig
from src.llm_search import LLMSearchStrategy, SearchResult
from src.metrics import ndcg_at_k
from src.openrouter_client import OpenRouterClient

logger = logging.getLogger(__name__)


@dataclass
class PositionBiasResult:
    """Result of evaluating position bias for a single query on a single model."""

    model: str
    query_id: int
    query_text: str
    cluster: str
    ndcg_by_placement: dict[str, float]  # {"start": 0.95, "middle": 0.80, "end": 0.92}
    bias_score: float  # max(ndcg) - min(ndcg)
    raw_results: dict[str, SearchResult] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "query_id": self.query_id,
            "query_text": self.query_text,
            "cluster": self.cluster,
            "ndcg_by_placement": self.ndcg_by_placement,
            "bias_score": self.bias_score,
        }


async def evaluate_position_bias(
    client: OpenRouterClient,
    model_config: ModelConfig,
    dataset: Dataset,
    placements: list[str] | None = None,
    k: int = 10,
) -> list[PositionBiasResult]:
    """Evaluate position bias for a model across all queries in the dataset.

    For each query, shuffles the document list so the relevant cluster appears
    at different positions (start, middle, end) and measures NDCG@10 for each.
    The bias score is the gap between the best and worst placement.

    Args:
        client: OpenRouter API client.
        model_config: Model to evaluate.
        dataset: Dataset containing documents and queries with ground truth.
        placements: List of placement positions to test. Defaults to
            ["start", "middle", "end"].
        k: Number of results to retrieve and evaluate.

    Returns:
        List of PositionBiasResult, one per query.
    """
    if placements is None:
        placements = ["start", "middle", "end"]

    strategy = LLMSearchStrategy(client, model_config)
    results: list[PositionBiasResult] = []

    for qi, query in enumerate(dataset.queries):
        relevant_ids = set(query.relevant_doc_ids)
        if not relevant_ids:
            logger.warning(
                "Query %d (%r) has no relevant doc IDs; skipping position bias eval.",
                query.id,
                query.text,
            )
            continue

        ndcg_by_placement: dict[str, float] = {}
        raw_results: dict[str, SearchResult] = {}

        for placement in placements:
            try:
                # Record texts of relevant docs before shuffle
                relevant_texts = {
                    doc.text for doc in dataset.documents
                    if doc.id in relevant_ids
                }

                shuffled_docs = shuffle_with_placement(
                    dataset.documents,
                    relevant_ids=relevant_ids,
                    placement=placement,
                    seed=query.id,
                )

                # After shuffling, documents have new IDs based on position.
                # Find new IDs of relevant docs by text match.
                new_relevant_ids = [
                    doc.id for doc in shuffled_docs
                    if doc.text in relevant_texts
                ]
                modified_query = Query(
                    id=query.id,
                    text=query.text,
                    relevant_doc_ids=new_relevant_ids,
                    cluster=query.cluster,
                )

                result = await strategy.search(
                    documents=shuffled_docs,
                    query=modified_query,
                    k=k,
                )

                ndcg = ndcg_at_k(result.retrieved_ids, set(new_relevant_ids), k)
                ndcg_by_placement[placement] = ndcg
                raw_results[placement] = result

                logger.debug(
                    "  Query %d [%s] placement=%s  NDCG@%d=%.3f",
                    query.id,
                    query.text[:40],
                    placement,
                    k,
                    ndcg,
                )

            except Exception:
                logger.exception(
                    "Error evaluating query %d placement=%s on %s",
                    query.id,
                    placement,
                    model_config.name,
                )
                # Record NaN-equivalent so the query is still in the results
                ndcg_by_placement[placement] = 0.0

        if ndcg_by_placement:
            scores = list(ndcg_by_placement.values())
            bias_score = max(scores) - min(scores)
        else:
            bias_score = 0.0

        bias_result = PositionBiasResult(
            model=model_config.name,
            query_id=query.id,
            query_text=query.text,
            cluster=query.cluster,
            ndcg_by_placement=ndcg_by_placement,
            bias_score=bias_score,
            raw_results=raw_results,
        )
        results.append(bias_result)

        logger.info(
            "[%d/%d] Query %d bias_score=%.3f  ndcg=%s",
            qi + 1,
            len(dataset.queries),
            query.id,
            bias_score,
            {p: f"{v:.3f}" for p, v in ndcg_by_placement.items()},
        )

    return results


def summarize_position_bias(results: list[PositionBiasResult]) -> dict:
    """Compute summary statistics from a set of position bias results.

    Returns:
        Dictionary with:
        - mean_bias_score: Average bias score across all queries.
        - mean_ndcg_by_placement: Average NDCG for each placement position.
        - worst_query: The query with the highest bias score.
        - queries_with_significant_bias: List of queries where bias > 0.10.
        - num_queries: Total number of queries evaluated.
    """
    if not results:
        return {
            "mean_bias_score": 0.0,
            "mean_ndcg_by_placement": {},
            "worst_query": None,
            "queries_with_significant_bias": [],
            "num_queries": 0,
        }

    # Mean bias score
    bias_scores = [r.bias_score for r in results]
    mean_bias = mean(bias_scores)

    # Mean NDCG per placement
    all_placements: set[str] = set()
    for r in results:
        all_placements.update(r.ndcg_by_placement.keys())

    mean_ndcg_by_placement: dict[str, float] = {}
    for placement in sorted(all_placements):
        scores = [
            r.ndcg_by_placement[placement]
            for r in results
            if placement in r.ndcg_by_placement
        ]
        mean_ndcg_by_placement[placement] = mean(scores) if scores else 0.0

    # Worst query (highest bias)
    worst = max(results, key=lambda r: r.bias_score)
    worst_query = {
        "query_id": worst.query_id,
        "query_text": worst.query_text,
        "cluster": worst.cluster,
        "bias_score": worst.bias_score,
        "ndcg_by_placement": worst.ndcg_by_placement,
    }

    # Significant bias queries (threshold: 0.10)
    significant = [
        {
            "query_id": r.query_id,
            "query_text": r.query_text,
            "bias_score": r.bias_score,
            "ndcg_by_placement": r.ndcg_by_placement,
        }
        for r in results
        if r.bias_score > 0.10
    ]

    return {
        "mean_bias_score": mean_bias,
        "mean_ndcg_by_placement": mean_ndcg_by_placement,
        "worst_query": worst_query,
        "queries_with_significant_bias": significant,
        "num_queries": len(results),
    }
