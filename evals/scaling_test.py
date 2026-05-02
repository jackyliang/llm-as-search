"""Scaling test: how does LLM search quality degrade as context fills up?

Runs a single model at increasing corpus sizes to measure the relationship
between context utilization and retrieval quality.

Usage:
    python -m evals.scaling_test
    python -m evals.scaling_test --model gemini-flash-lite --sizes 1000,3000,5000,7000
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from statistics import mean

from dotenv import load_dotenv

from evals.dataset import load_cqadupstack
from src.config import MODELS, ModelConfig
from src.llm_search import LLMSearchStrategy
from src.metrics import aggregate_reliability
from src.openrouter_client import OpenRouterClient


async def run_scaling_test(
    client: OpenRouterClient,
    model_config: ModelConfig,
    subdomain: str,
    sizes: list[int],
    max_queries: int = 50,
    seed: int = 42,
) -> list[dict]:
    results = []

    for doc_count in sizes:
        print(f"\n{'='*60}")
        print(f"Testing {model_config.name} with {doc_count} docs...")
        print(f"{'='*60}")

        dataset = load_cqadupstack(
            subdomain=subdomain,
            max_docs=doc_count,
            max_queries=max_queries,
            seed=seed,
        )

        strategy = LLMSearchStrategy(client, model_config)
        all_metrics: list[dict[str, float]] = []
        latencies: list[float] = []
        costs: list[float] = []
        reliabilities = []
        errors = 0

        for qi, query in enumerate(dataset.queries):
            try:
                result = await strategy.search(
                    documents=dataset.documents,
                    query=query,
                    k=10,
                )
                all_metrics.append(result.quality_metrics)
                latencies.append(result.response.latency_ms)
                costs.append(result.response.cost)
                reliabilities.append(result.reliability)

                if (qi + 1) % 10 == 0:
                    avg_ndcg = mean(m["ndcg"] for m in all_metrics)
                    print(f"  [{qi+1}/{len(dataset.queries)}] running NDCG={avg_ndcg:.3f}, "
                          f"latency={mean(latencies):.0f}ms")

            except Exception as e:
                errors += 1
                print(f"  [{qi+1}/{len(dataset.queries)}] ERROR: {e}")

        if not all_metrics:
            print(f"  All queries failed for {doc_count} docs!")
            results.append({
                "docs": doc_count,
                "error": True,
            })
            continue

        est_tokens = doc_count * 135
        context_fill = est_tokens / model_config.context_window

        reliability = aggregate_reliability(reliabilities)

        row = {
            "docs": doc_count,
            "est_tokens": est_tokens,
            "context_fill": context_fill,
            "ndcg": mean(m["ndcg"] for m in all_metrics),
            "recall": mean(m["recall"] for m in all_metrics),
            "mrr": mean(m["mrr"] for m in all_metrics),
            "precision": mean(m["precision"] for m in all_metrics),
            "latency_p50": sorted(latencies)[len(latencies) // 2],
            "latency_mean": mean(latencies),
            "cost_per_query": mean(costs),
            "total_cost": sum(costs),
            "parse_rate": reliability["json_parse_rate"],
            "hallucination_rate": reliability["hallucination_rate"],
            "queries": len(all_metrics),
            "errors": errors,
        }
        results.append(row)

        print(f"\n  Results for {doc_count} docs (~{context_fill:.0%} context fill):")
        print(f"    NDCG@10:    {row['ndcg']:.3f}")
        print(f"    Recall@10:  {row['recall']:.3f}")
        print(f"    Latency:    {row['latency_p50']:.0f}ms (p50)")
        print(f"    Cost/query: ${row['cost_per_query']:.4f}")
        print(f"    Parse rate: {row['parse_rate']:.1%}")
        print(f"    Halluc:     {row['hallucination_rate']:.1%}")
        print(f"    Errors:     {errors}/{len(dataset.queries)}")

    return results


def print_summary_table(model_name: str, results: list[dict]) -> None:
    print(f"\n{'='*80}")
    print(f"SCALING RESULTS: {model_name}")
    print(f"{'='*80}")
    print(f"{'Docs':>7} {'Fill':>7} {'NDCG@10':>8} {'Recall':>8} {'Latency':>10} {'Cost/q':>10} {'Parse':>7} {'Halluc':>7}")
    print("-" * 80)
    for r in results:
        if r.get("error"):
            print(f"{r['docs']:>7} {'—':>7} {'FAILED':>8}")
            continue
        print(
            f"{r['docs']:>7} "
            f"{r['context_fill']:>6.0%} "
            f"{r['ndcg']:>8.3f} "
            f"{r['recall']:>8.3f} "
            f"{r['latency_p50']:>8.0f}ms "
            f"${r['cost_per_query']:>8.4f} "
            f"{r['parse_rate']:>6.0%} "
            f"{r['hallucination_rate']:>6.1%}"
        )
    print("-" * 80)
    total_cost = sum(r.get("total_cost", 0) for r in results)
    print(f"{'Total cost:':>50} ${total_cost:.2f}")
    print()


async def main() -> None:
    load_dotenv()

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("Error: OPENROUTER_API_KEY not found in environment.", file=sys.stderr)
        sys.exit(1)

    parser = argparse.ArgumentParser(description="LLM search scaling test")
    parser.add_argument(
        "--model", type=str, default="gemini-flash-lite",
        help=f"Model slug. Available: {', '.join(MODELS.keys())}",
    )
    parser.add_argument(
        "--exacto", action="store_true",
        help="Use OpenRouter :exacto variant for quality-first provider routing",
    )
    parser.add_argument(
        "--sizes", type=str, default="1000,3000,5000,7000",
        help="Comma-separated corpus sizes to test. Default: 1000,3000,5000,7000",
    )
    parser.add_argument(
        "--subdomain", type=str, default="android",
        help="CQADupstack subdomain. Default: android",
    )
    parser.add_argument(
        "--queries", type=int, default=50,
        help="Number of queries per size. Default: 50",
    )
    args = parser.parse_args()

    if args.model not in MODELS:
        print(f"Error: Unknown model '{args.model}'. Available: {', '.join(MODELS.keys())}", file=sys.stderr)
        sys.exit(1)

    model_config = MODELS[args.model]
    if args.exacto:
        # Replace the model config with an exacto variant
        from dataclasses import replace
        model_config = replace(
            model_config,
            openrouter_id=model_config.openrouter_id + ":exacto",
            name=model_config.name + " (exacto)",
        )
    sizes = [int(s.strip()) for s in args.sizes.split(",")]

    print(f"Model: {model_config.name} ({model_config.openrouter_id})")
    print(f"Context window: {model_config.context_window:,} tokens")
    print(f"Sizes to test: {sizes}")
    print(f"Queries per size: {args.queries}")

    async with OpenRouterClient(api_key) as client:
        start = time.monotonic()
        results = await run_scaling_test(
            client=client,
            model_config=model_config,
            subdomain=args.subdomain,
            sizes=sizes,
            max_queries=args.queries,
        )
        elapsed = time.monotonic() - start

    print_summary_table(model_config.name, results)
    print(f"Completed in {elapsed:.0f}s")


if __name__ == "__main__":
    asyncio.run(main())
