"""Main benchmark runner for the LLM-as-semantic-search evaluation.

Orchestrates all 5 experiments:
  1. Baseline LLM search (no position manipulation)
  2. Position bias measurement
  3. Chunked search (mitigation for position bias)
  4. Reliability and hallucination testing
  5. Hybrid cascade pre-filter + LLM rerank

Usage:
    python -m evals.benchmark
    python -m evals.benchmark --models claude-sonnet,gpt-5.4 --experiments baseline,reliability
    python -m evals.benchmark --dataset-size 1000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

from evals.dataset import (
    AVAILABLE_SUBDOMAINS,
    Dataset,
    Document,
    Query,
    format_for_prompt,
    load_cqadupstack,
    load_standard_400,
    load_standard_1000,
)
from evals.position_bias import evaluate_position_bias, summarize_position_bias
from src.config import MODELS, ModelConfig
from src.llm_search import LLMSearchStrategy, SearchResult
from src.metrics import (
    ReliabilityMetrics,
    aggregate_reliability,
    compute_all_metrics,
    ndcg_at_k,
)
from src.openrouter_client import OpenRouterClient

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ALL_EXPERIMENTS = ["baseline", "position_bias", "chunked", "reliability", "hybrid"]

ADVERSARIAL_QUERIES = [
    Query(id=-1, text="update", relevant_doc_ids=[], cluster="ambiguous"),
    Query(id=-2, text="ticket #42 about billing", relevant_doc_ids=[], cluster="adversarial"),
    Query(id=-3, text="quantum physics research", relevant_doc_ids=[], cluster="irrelevant"),
]

RESULTS_DIR = Path(__file__).resolve().parent / "results"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ExperimentResult:
    """Result of a single experiment for a single model."""

    experiment: str          # "baseline", "position_bias", "chunked", "reliability", "hybrid"
    model: str
    results: list[dict]      # per-query results
    summary: dict            # aggregated metrics

    def to_dict(self) -> dict:
        return {
            "experiment": self.experiment,
            "model": self.model,
            "results": self.results,
            "summary": self.summary,
        }


@dataclass
class BenchmarkReport:
    """Complete benchmark report containing all experiment results."""

    timestamp: str
    dataset_name: str
    experiments: list[ExperimentResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "dataset_name": self.dataset_name,
            "experiments": [e.to_dict() for e in self.experiments],
        }

    def save(self, path: str) -> None:
        """Save the report as a JSON file."""
        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info("Report saved to %s", filepath)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def simple_keyword_score(query: str, doc: str) -> float:
    """Compute a simple keyword-overlap score between a query and document.

    Used as a cheap pre-filter in the hybrid experiment to simulate a
    traditional retrieval stage before LLM reranking.
    """
    query_words = set(query.lower().split())
    doc_words = set(doc.lower().split())
    return len(query_words & doc_words) / max(len(query_words), 1)


def _search_result_to_dict(result: SearchResult) -> dict:
    """Convert a SearchResult to a JSON-serializable dict."""
    return {
        "query_id": result.query_id,
        "model": result.model,
        "retrieved_ids": result.retrieved_ids,
        "used_structured_output": result.used_structured_output,
        "used_chunking": result.used_chunking,
        "quality_metrics": result.quality_metrics,
        "latency_ms": result.response.latency_ms,
        "cost": result.response.cost,
        "input_tokens": result.response.input_tokens,
        "output_tokens": result.response.output_tokens,
        "reliability": {
            "json_parse_success": result.reliability.json_parse_success,
            "schema_compliant": result.reliability.schema_compliant,
            "hallucinated_ids": result.reliability.hallucinated_ids,
            "duplicate_ids": result.reliability.duplicate_ids,
            "result_count": result.reliability.result_count,
        },
    }


def _format_table(headers: list[str], rows: list[list[str]], min_width: int = 10) -> str:
    """Format a simple ASCII table for terminal output."""
    col_widths = [
        max(min_width, len(h), *(len(row[i]) for row in rows))
        for i, h in enumerate(headers)
    ]

    sep = "+" + "+".join("-" * (w + 2) for w in col_widths) + "+"
    header_line = "|" + "|".join(f" {h:<{w}} " for h, w in zip(headers, col_widths)) + "|"

    lines = [sep, header_line, sep]
    for row in rows:
        line = "|" + "|".join(f" {cell:<{w}} " for cell, w in zip(row, col_widths)) + "|"
        lines.append(line)
    lines.append(sep)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# BenchmarkRunner
# ---------------------------------------------------------------------------

class BenchmarkRunner:
    """Orchestrates all experiments across models and saves results."""

    def __init__(
        self,
        api_key: str,
        models: list[ModelConfig] | None = None,
        dataset: Dataset | None = None,
    ):
        self.api_key = api_key
        self.client = OpenRouterClient(api_key)
        self.models = models if models is not None else list(MODELS.values())
        self.dataset = dataset if dataset is not None else load_standard_400()

    async def close(self) -> None:
        await self.client.close()

    # -- Experiment 1: Baseline -----------------------------------------------

    async def run_experiment_1_baseline(
        self, model_config: ModelConfig
    ) -> ExperimentResult:
        """Run baseline LLM search (no position manipulation) for a model.

        For each query: run search, collect SearchResult, compute retrieval
        metrics and cost/latency statistics.
        """
        strategy = LLMSearchStrategy(self.client, model_config)
        per_query_results: list[dict] = []
        all_metrics: list[dict[str, float]] = []
        latencies: list[float] = []
        costs: list[float] = []

        for query in self.dataset.queries:
            try:
                result = await strategy.search(
                    documents=self.dataset.documents,
                    query=query,
                    k=10,
                )
                result_dict = _search_result_to_dict(result)
                per_query_results.append(result_dict)
                all_metrics.append(result.quality_metrics)
                latencies.append(result.response.latency_ms)
                costs.append(result.response.cost)
            except Exception:
                logger.exception(
                    "Baseline search failed for query %d on %s",
                    query.id,
                    model_config.name,
                )
                per_query_results.append({
                    "query_id": query.id,
                    "error": True,
                    "model": model_config.name,
                })

        # Aggregate summary
        summary: dict = {}
        if all_metrics:
            for metric_name in ("ndcg", "recall", "mrr", "precision"):
                values = [m[metric_name] for m in all_metrics if metric_name in m]
                summary[f"mean_{metric_name}"] = mean(values) if values else 0.0

        if latencies:
            sorted_lat = sorted(latencies)
            summary["mean_latency_ms"] = mean(latencies)
            summary["p50_latency_ms"] = sorted_lat[len(sorted_lat) // 2]
            summary["p95_latency_ms"] = sorted_lat[int(len(sorted_lat) * 0.95)]

        if costs:
            summary["mean_cost_per_query"] = mean(costs)
            summary["total_cost"] = sum(costs)

        summary["num_queries"] = len(self.dataset.queries)
        summary["num_succeeded"] = len(all_metrics)
        summary["num_failed"] = len(self.dataset.queries) - len(all_metrics)

        return ExperimentResult(
            experiment="baseline",
            model=model_config.name,
            results=per_query_results,
            summary=summary,
        )

    # -- Experiment 2: Position bias ------------------------------------------

    async def run_experiment_2_position_bias(
        self, model_config: ModelConfig
    ) -> ExperimentResult:
        """Run position bias evaluation using evaluate_position_bias()."""
        bias_results = await evaluate_position_bias(
            client=self.client,
            model_config=model_config,
            dataset=self.dataset,
            placements=["start", "middle", "end"],
            k=10,
        )

        per_query_results = [r.to_dict() for r in bias_results]
        summary = summarize_position_bias(bias_results)

        return ExperimentResult(
            experiment="position_bias",
            model=model_config.name,
            results=per_query_results,
            summary=summary,
        )

    # -- Experiment 3: Chunked search -----------------------------------------

    async def run_experiment_3_chunked(
        self,
        model_config: ModelConfig,
        chunk_sizes: list[int] | None = None,
    ) -> ExperimentResult:
        """Run chunked search and compare to single-pass baseline.

        For each query and chunk size, splits documents into chunks, runs
        search on each chunk independently, merges candidates, and reranks.
        """
        if chunk_sizes is None:
            chunk_sizes = [100]

        strategy = LLMSearchStrategy(self.client, model_config)
        per_query_results: list[dict] = []

        # We'll collect per-chunk-size aggregated metrics
        metrics_by_chunk_size: dict[int, list[dict[str, float]]] = {
            cs: [] for cs in chunk_sizes
        }
        costs_by_chunk_size: dict[int, list[float]] = {cs: [] for cs in chunk_sizes}
        latencies_by_chunk_size: dict[int, list[float]] = {cs: [] for cs in chunk_sizes}

        for query in self.dataset.queries:
            relevant_ids = set(query.relevant_doc_ids)

            for chunk_size in chunk_sizes:
                try:
                    result = await strategy.search_chunked(
                        documents=self.dataset.documents,
                        query=query,
                        chunk_size=chunk_size,
                        k=10,
                    )

                    result_dict = _search_result_to_dict(result)
                    result_dict["chunk_size"] = chunk_size
                    per_query_results.append(result_dict)

                    metrics_by_chunk_size[chunk_size].append(result.quality_metrics)
                    costs_by_chunk_size[chunk_size].append(result.response.cost)
                    latencies_by_chunk_size[chunk_size].append(result.response.latency_ms)

                except Exception:
                    logger.exception(
                        "Chunked search failed for query %d chunk_size=%d on %s",
                        query.id,
                        chunk_size,
                        model_config.name,
                    )
                    per_query_results.append({
                        "query_id": query.id,
                        "chunk_size": chunk_size,
                        "error": True,
                        "model": model_config.name,
                    })

        # Summary: per-chunk-size NDCG, cost, latency
        summary: dict = {}
        for cs in chunk_sizes:
            metrics = metrics_by_chunk_size[cs]
            costs = costs_by_chunk_size[cs]
            latencies = latencies_by_chunk_size[cs]

            cs_key = f"chunk_{cs}"
            if metrics:
                summary[f"{cs_key}_mean_ndcg"] = mean(
                    m["ndcg"] for m in metrics if "ndcg" in m
                )
                summary[f"{cs_key}_mean_recall"] = mean(
                    m["recall"] for m in metrics if "recall" in m
                )
            if costs:
                summary[f"{cs_key}_mean_cost"] = mean(costs)
                summary[f"{cs_key}_total_cost"] = sum(costs)
            if latencies:
                summary[f"{cs_key}_mean_latency_ms"] = mean(latencies)

        summary["chunk_sizes_tested"] = chunk_sizes
        summary["num_queries"] = len(self.dataset.queries)

        return ExperimentResult(
            experiment="chunked",
            model=model_config.name,
            results=per_query_results,
            summary=summary,
        )

    # -- Experiment 4: Reliability --------------------------------------------

    async def run_experiment_4_reliability(
        self,
        model_config: ModelConfig,
        runs_per_query: int = 3,
    ) -> ExperimentResult:
        """Test reliability: JSON parsing, schema compliance, hallucination.

        Runs each query multiple times and also tests adversarial queries.
        For adversarial queries (no ground truth), only reliability metrics
        are measured, not NDCG.
        """
        strategy = LLMSearchStrategy(self.client, model_config)
        per_query_results: list[dict] = []
        all_reliability: list[ReliabilityMetrics] = []
        all_quality: list[dict[str, float]] = []

        # Standard queries -- run multiple times each
        for query in self.dataset.queries:
            run_results: list[dict] = []

            for run_idx in range(runs_per_query):
                try:
                    result = await strategy.search(
                        documents=self.dataset.documents,
                        query=query,
                        k=10,
                        temperature=0,
                    )

                    run_dict = _search_result_to_dict(result)
                    run_dict["run_index"] = run_idx
                    run_results.append(run_dict)

                    all_reliability.append(result.reliability)
                    all_quality.append(result.quality_metrics)

                except Exception:
                    logger.exception(
                        "Reliability run %d failed for query %d on %s",
                        run_idx,
                        query.id,
                        model_config.name,
                    )
                    run_results.append({
                        "query_id": query.id,
                        "run_index": run_idx,
                        "error": True,
                    })

            # Check consistency across runs
            retrieved_sets = []
            for rr in run_results:
                if "retrieved_ids" in rr:
                    retrieved_sets.append(set(rr["retrieved_ids"]))

            consistency = _compute_consistency(retrieved_sets)

            per_query_results.append({
                "query_id": query.id,
                "query_text": query.text,
                "query_type": "standard",
                "runs": run_results,
                "consistency": consistency,
            })

        # Adversarial queries -- no ground truth, measure reliability only
        adversarial_reliability: list[ReliabilityMetrics] = []

        for adv_query in ADVERSARIAL_QUERIES:
            run_results = []

            for run_idx in range(runs_per_query):
                try:
                    result = await strategy.search(
                        documents=self.dataset.documents,
                        query=adv_query,
                        k=10,
                        temperature=0,
                    )

                    run_dict = _search_result_to_dict(result)
                    run_dict["run_index"] = run_idx
                    run_results.append(run_dict)

                    all_reliability.append(result.reliability)
                    adversarial_reliability.append(result.reliability)

                except Exception:
                    logger.exception(
                        "Adversarial reliability run %d failed for query %d on %s",
                        run_idx,
                        adv_query.id,
                        model_config.name,
                    )
                    run_results.append({
                        "query_id": adv_query.id,
                        "run_index": run_idx,
                        "error": True,
                    })

            retrieved_sets = []
            for rr in run_results:
                if "retrieved_ids" in rr:
                    retrieved_sets.append(set(rr["retrieved_ids"]))

            consistency = _compute_consistency(retrieved_sets)

            per_query_results.append({
                "query_id": adv_query.id,
                "query_text": adv_query.text,
                "query_type": "adversarial",
                "cluster": adv_query.cluster,
                "runs": run_results,
                "consistency": consistency,
            })

        # Aggregate summaries
        reliability_summary = aggregate_reliability(all_reliability)

        adversarial_summary = aggregate_reliability(adversarial_reliability)

        quality_summary: dict[str, float] = {}
        if all_quality:
            for metric_name in ("ndcg", "recall", "mrr", "precision"):
                values = [m[metric_name] for m in all_quality if metric_name in m]
                quality_summary[f"mean_{metric_name}"] = mean(values) if values else 0.0

        summary = {
            **reliability_summary,
            "adversarial_reliability": adversarial_summary,
            "quality": quality_summary,
            "runs_per_query": runs_per_query,
            "num_standard_queries": len(self.dataset.queries),
            "num_adversarial_queries": len(ADVERSARIAL_QUERIES),
        }

        return ExperimentResult(
            experiment="reliability",
            model=model_config.name,
            results=per_query_results,
            summary=summary,
        )

    # -- Experiment 5: Hybrid cascade pre-filter + LLM rerank -----------------

    async def run_experiment_5_hybrid(
        self, model_config: ModelConfig
    ) -> ExperimentResult:
        """Simulate hybrid architecture: keyword pre-filter + LLM reranker.

        1. Score all documents with simple_keyword_score.
        2. Take the top 50 as candidates.
        3. Feed the 50 candidates to the LLM reranker.
        4. Compare quality and cost vs full-context search.
        """
        strategy = LLMSearchStrategy(self.client, model_config)
        per_query_results: list[dict] = []
        rerank_metrics: list[dict[str, float]] = []
        rerank_latencies: list[float] = []
        rerank_costs: list[float] = []

        for query in self.dataset.queries:
            relevant_ids = set(query.relevant_doc_ids)

            try:
                # Step 1: Simple keyword pre-filter
                scored = [
                    (doc, simple_keyword_score(query.text, doc.text))
                    for doc in self.dataset.documents
                ]
                scored.sort(key=lambda x: x[1], reverse=True)
                top_candidates = [doc for doc, _score in scored[:50]]

                # Track how many relevant docs survived the pre-filter
                candidate_ids = {doc.id for doc in top_candidates}
                relevant_in_candidates = len(relevant_ids & candidate_ids)

                # Step 2: LLM rerank on the 50 candidates
                result = await strategy.rerank(
                    candidates=top_candidates,
                    query=query,
                    k=10,
                )

                result_dict = _search_result_to_dict(result)
                result_dict["prefilter_candidates"] = len(top_candidates)
                result_dict["relevant_in_candidates"] = relevant_in_candidates
                result_dict["relevant_total"] = len(relevant_ids)
                per_query_results.append(result_dict)

                rerank_metrics.append(result.quality_metrics)
                rerank_latencies.append(result.response.latency_ms)
                rerank_costs.append(result.response.cost)

            except Exception:
                logger.exception(
                    "Hybrid search failed for query %d on %s",
                    query.id,
                    model_config.name,
                )
                per_query_results.append({
                    "query_id": query.id,
                    "error": True,
                    "model": model_config.name,
                })

        # Summary
        summary: dict = {}
        if rerank_metrics:
            for metric_name in ("ndcg", "recall", "mrr", "precision"):
                values = [m[metric_name] for m in rerank_metrics if metric_name in m]
                summary[f"mean_{metric_name}"] = mean(values) if values else 0.0

        if rerank_latencies:
            sorted_lat = sorted(rerank_latencies)
            summary["mean_latency_ms"] = mean(rerank_latencies)
            summary["p50_latency_ms"] = sorted_lat[len(sorted_lat) // 2]
            summary["p95_latency_ms"] = sorted_lat[int(len(sorted_lat) * 0.95)]

        if rerank_costs:
            summary["mean_cost_per_query"] = mean(rerank_costs)
            summary["total_cost"] = sum(rerank_costs)

        # Pre-filter recall: how often the keyword filter kept all relevant docs
        prefilter_recalls = []
        for r in per_query_results:
            if "relevant_in_candidates" in r and "relevant_total" in r:
                total = r["relevant_total"]
                if total > 0:
                    prefilter_recalls.append(r["relevant_in_candidates"] / total)
        if prefilter_recalls:
            summary["prefilter_recall"] = mean(prefilter_recalls)

        summary["num_queries"] = len(self.dataset.queries)
        summary["num_succeeded"] = len(rerank_metrics)

        return ExperimentResult(
            experiment="hybrid",
            model=model_config.name,
            results=per_query_results,
            summary=summary,
        )

    # -- Run all experiments --------------------------------------------------

    async def run_all(
        self,
        experiments: list[str] | None = None,
    ) -> BenchmarkReport:
        """Run selected (or all) experiments for all configured models.

        Args:
            experiments: Subset of experiment names to run. Defaults to all 5.
                Valid names: "baseline", "position_bias", "chunked",
                "reliability", "hybrid".

        Returns:
            A BenchmarkReport with all results.
        """
        if experiments is None:
            experiments = list(ALL_EXPERIMENTS)

        # Validate experiment names
        invalid = set(experiments) - set(ALL_EXPERIMENTS)
        if invalid:
            raise ValueError(
                f"Unknown experiments: {invalid}. Valid: {ALL_EXPERIMENTS}"
            )

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        report = BenchmarkReport(
            timestamp=timestamp,
            dataset_name=self.dataset.name,
        )

        total_tasks = len(self.models) * len(experiments)
        task_num = 0

        for model_config in self.models:
            for experiment_name in experiments:
                task_num += 1
                print(
                    f"[{task_num}/{total_tasks}] Running {experiment_name} "
                    f"for {model_config.name}... "
                    f"{len(self.dataset.queries)} queries",
                    flush=True,
                )

                try:
                    result = await self._run_single_experiment(
                        experiment_name, model_config
                    )
                    report.experiments.append(result)
                    print(f"  -> Done. Summary: {_brief_summary(result.summary)}")
                except Exception:
                    logger.exception(
                        "Experiment %s failed entirely for %s",
                        experiment_name,
                        model_config.name,
                    )
                    print(
                        f"  -> FAILED (see logs). Continuing with next.",
                        file=sys.stderr,
                    )
                    report.experiments.append(
                        ExperimentResult(
                            experiment=experiment_name,
                            model=model_config.name,
                            results=[],
                            summary={"error": True},
                        )
                    )

        return report

    async def _run_single_experiment(
        self, name: str, model_config: ModelConfig
    ) -> ExperimentResult:
        dispatch = {
            "baseline": self.run_experiment_1_baseline,
            "position_bias": self.run_experiment_2_position_bias,
            "chunked": self.run_experiment_3_chunked,
            "reliability": self.run_experiment_4_reliability,
            "hybrid": self.run_experiment_5_hybrid,
        }
        runner = dispatch[name]
        return await runner(model_config)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _compute_consistency(retrieved_sets: list[set[int]]) -> dict:
    """Compute pairwise Jaccard similarity across multiple runs."""
    if len(retrieved_sets) < 2:
        return {"jaccard_mean": 1.0, "jaccard_min": 1.0, "num_runs": len(retrieved_sets)}

    jaccards: list[float] = []
    for i in range(len(retrieved_sets)):
        for j in range(i + 1, len(retrieved_sets)):
            a, b = retrieved_sets[i], retrieved_sets[j]
            union = a | b
            if not union:
                jaccards.append(1.0)
            else:
                jaccards.append(len(a & b) / len(union))

    return {
        "jaccard_mean": mean(jaccards),
        "jaccard_min": min(jaccards),
        "num_runs": len(retrieved_sets),
    }


def _brief_summary(summary: dict) -> str:
    """Format a one-line summary string from an experiment summary dict."""
    parts: list[str] = []

    if "mean_ndcg" in summary:
        parts.append(f"NDCG={summary['mean_ndcg']:.3f}")
    if "mean_recall" in summary:
        parts.append(f"Recall={summary['mean_recall']:.3f}")
    if "mean_bias_score" in summary:
        parts.append(f"Bias={summary['mean_bias_score']:.3f}")
    if "json_parse_rate" in summary:
        parts.append(f"ParseRate={summary['json_parse_rate']:.1%}")
    if "hallucination_rate" in summary:
        parts.append(f"Halluc={summary['hallucination_rate']:.1%}")
    if "total_cost" in summary:
        parts.append(f"Cost=${summary['total_cost']:.4f}")
    if "mean_latency_ms" in summary:
        parts.append(f"Latency={summary['mean_latency_ms']:.0f}ms")
    if "prefilter_recall" in summary:
        parts.append(f"PrefilterRecall={summary['prefilter_recall']:.3f}")
    if summary.get("error"):
        parts.append("ERROR")

    return ", ".join(parts) if parts else "(no metrics)"


# ---------------------------------------------------------------------------
# Summary table printer
# ---------------------------------------------------------------------------

def print_summary_table(report: BenchmarkReport) -> None:
    """Print a formatted summary table of all experiment results to stdout."""
    print("\n" + "=" * 80)
    print(f"BENCHMARK RESULTS  |  Dataset: {report.dataset_name}  |  {report.timestamp}")
    print("=" * 80)

    # Group results by experiment
    by_experiment: dict[str, list[ExperimentResult]] = {}
    for result in report.experiments:
        by_experiment.setdefault(result.experiment, []).append(result)

    # Baseline table
    if "baseline" in by_experiment:
        print("\n--- Experiment 1: Baseline LLM Search ---")
        headers = ["Model", "NDCG@10", "Recall@10", "MRR@10", "Prec@10", "Latency(ms)", "Cost/query", "Total Cost"]
        rows = []
        for result in by_experiment["baseline"]:
            s = result.summary
            rows.append([
                result.model,
                f"{s.get('mean_ndcg', 0):.3f}",
                f"{s.get('mean_recall', 0):.3f}",
                f"{s.get('mean_mrr', 0):.3f}",
                f"{s.get('mean_precision', 0):.3f}",
                f"{s.get('mean_latency_ms', 0):.0f}",
                f"${s.get('mean_cost_per_query', 0):.4f}",
                f"${s.get('total_cost', 0):.4f}",
            ])
        print(_format_table(headers, rows))

    # Position bias table
    if "position_bias" in by_experiment:
        print("\n--- Experiment 2: Position Bias ---")
        headers = ["Model", "Mean Bias", "NDCG(start)", "NDCG(mid)", "NDCG(end)", "Sig. Bias Queries"]
        rows = []
        for result in by_experiment["position_bias"]:
            s = result.summary
            ndcg_by_p = s.get("mean_ndcg_by_placement", {})
            sig = s.get("queries_with_significant_bias", [])
            rows.append([
                result.model,
                f"{s.get('mean_bias_score', 0):.3f}",
                f"{ndcg_by_p.get('start', 0):.3f}",
                f"{ndcg_by_p.get('middle', 0):.3f}",
                f"{ndcg_by_p.get('end', 0):.3f}",
                str(len(sig)),
            ])
        print(_format_table(headers, rows))

    # Chunked table
    if "chunked" in by_experiment:
        print("\n--- Experiment 3: Chunked Search ---")
        headers = ["Model", "Chunk Size", "Mean NDCG", "Mean Recall", "Mean Cost", "Mean Latency(ms)"]
        rows = []
        for result in by_experiment["chunked"]:
            s = result.summary
            for cs in s.get("chunk_sizes_tested", []):
                cs_key = f"chunk_{cs}"
                rows.append([
                    result.model,
                    str(cs),
                    f"{s.get(f'{cs_key}_mean_ndcg', 0):.3f}",
                    f"{s.get(f'{cs_key}_mean_recall', 0):.3f}",
                    f"${s.get(f'{cs_key}_mean_cost', 0):.4f}",
                    f"{s.get(f'{cs_key}_mean_latency_ms', 0):.0f}",
                ])
        print(_format_table(headers, rows))

    # Reliability table
    if "reliability" in by_experiment:
        print("\n--- Experiment 4: Reliability ---")
        headers = ["Model", "JSON Parse", "Schema OK", "Halluc Rate", "Dup Rate", "Consistency"]
        rows = []
        for result in by_experiment["reliability"]:
            s = result.summary
            # Compute average consistency from per-query results
            consistencies = [
                r["consistency"]["jaccard_mean"]
                for r in result.results
                if "consistency" in r and "jaccard_mean" in r.get("consistency", {})
            ]
            avg_consistency = mean(consistencies) if consistencies else 0.0

            rows.append([
                result.model,
                f"{s.get('json_parse_rate', 0):.1%}",
                f"{s.get('schema_compliance_rate', 0):.1%}",
                f"{s.get('hallucination_rate', 0):.1%}",
                f"{s.get('duplication_rate', 0):.1%}",
                f"{avg_consistency:.3f}",
            ])
        print(_format_table(headers, rows))

    # Hybrid table
    if "hybrid" in by_experiment:
        print("\n--- Experiment 5: Hybrid (Pre-filter + LLM Rerank) ---")
        headers = ["Model", "NDCG@10", "Recall@10", "Prefilter Recall", "Latency(ms)", "Cost/query"]
        rows = []
        for result in by_experiment["hybrid"]:
            s = result.summary
            rows.append([
                result.model,
                f"{s.get('mean_ndcg', 0):.3f}",
                f"{s.get('mean_recall', 0):.3f}",
                f"{s.get('prefilter_recall', 0):.3f}",
                f"{s.get('mean_latency_ms', 0):.0f}",
                f"${s.get('mean_cost_per_query', 0):.4f}",
            ])
        print(_format_table(headers, rows))

    print()


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

async def main() -> None:
    load_dotenv()

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print(
            "Error: OPENROUTER_API_KEY not found in environment. "
            "Set it in .env or export it.",
            file=sys.stderr,
        )
        sys.exit(1)

    parser = argparse.ArgumentParser(
        description="LLM-as-semantic-search benchmark runner"
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated model slugs (e.g. claude-sonnet,gpt-5.4). Default: all models.",
    )
    parser.add_argument(
        "--experiments",
        type=str,
        default=None,
        help=(
            "Comma-separated experiment names to run. "
            f"Valid: {', '.join(ALL_EXPERIMENTS)}. Default: all."
        ),
    )
    parser.add_argument(
        "--dataset-size",
        type=int,
        choices=[400, 1000],
        default=400,
        help="Dataset size to use (400 or 1000 documents). Default: 400.",
    )
    parser.add_argument(
        "--subdomain",
        type=str,
        default="android",
        choices=AVAILABLE_SUBDOMAINS,
        help="CQADupstack subdomain to use. Default: android.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path for the JSON report. Default: evals/results/{timestamp}.json",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose/debug logging.",
    )

    args = parser.parse_args()

    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Resolve models
    selected_models: list[ModelConfig] | None = None
    if args.models:
        slugs = [s.strip() for s in args.models.split(",")]
        selected_models = []
        for slug in slugs:
            if slug not in MODELS:
                print(
                    f"Error: Unknown model slug '{slug}'. "
                    f"Available: {', '.join(MODELS.keys())}",
                    file=sys.stderr,
                )
                sys.exit(1)
            selected_models.append(MODELS[slug])

    # Resolve experiments
    selected_experiments: list[str] | None = None
    if args.experiments:
        selected_experiments = [e.strip() for e in args.experiments.split(",")]
        invalid = set(selected_experiments) - set(ALL_EXPERIMENTS)
        if invalid:
            print(
                f"Error: Unknown experiments: {invalid}. "
                f"Valid: {', '.join(ALL_EXPERIMENTS)}",
                file=sys.stderr,
            )
            sys.exit(1)

    # Load dataset
    if args.dataset_size == 1000:
        dataset = load_standard_1000(subdomain=args.subdomain)
        print(f"Loaded dataset: {dataset.name} ({len(dataset.documents)} documents, {len(dataset.queries)} queries)")
    else:
        dataset = load_standard_400(subdomain=args.subdomain)
        print(f"Loaded dataset: {dataset.name} ({len(dataset.documents)} documents, {len(dataset.queries)} queries)")

    # Run benchmark
    runner = BenchmarkRunner(
        api_key=api_key,
        models=selected_models,
        dataset=dataset,
    )

    try:
        start_time = time.monotonic()
        report = await runner.run_all(experiments=selected_experiments)
        elapsed = time.monotonic() - start_time

        print(f"\nBenchmark completed in {elapsed:.1f}s")

        # Save results
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        output_path = args.output or str(RESULTS_DIR / f"{report.timestamp}.json")
        report.save(output_path)
        print(f"Results saved to: {output_path}")

        # Print summary table
        print_summary_table(report)

    finally:
        await runner.close()


if __name__ == "__main__":
    asyncio.run(main())
