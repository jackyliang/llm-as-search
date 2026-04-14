from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from evals.dataset import Document, Query, format_for_prompt
from src.config import STRUCTURED_OUTPUT_SCHEMA, ModelConfig
from src.metrics import (
    ReliabilityMetrics,
    compute_all_metrics,
    evaluate_reliability,
    parse_llm_response,
)
from src.openrouter_client import LLMResponse, OpenRouterClient


ZERO_METRICS: dict[str, float] = {
    "ndcg": 0.0,
    "recall": 0.0,
    "mrr": 0.0,
    "precision": 0.0,
}


@dataclass
class SearchResult:
    query_id: int
    model: str
    retrieved_ids: list[int]
    raw_response: str
    response: LLMResponse
    reliability: ReliabilityMetrics
    quality_metrics: dict[str, float]
    used_structured_output: bool
    used_chunking: bool


class LLMSearchStrategy:
    PROMPT_TEMPLATE = (
        'You are a search engine. Below are {n} documents, each with an ID.\n'
        '\n'
        '{documents}\n'
        '\n'
        'Query: "{query}"\n'
        '\n'
        'Return the IDs of the {k} most relevant documents as a JSON array, '
        'most relevant first.\n'
        'Output ONLY the JSON array, nothing else. Example: [42, 17, 3, ...]'
    )

    RERANK_TEMPLATE = (
        'You are a search result re-ranker. Below are {n} candidate documents, '
        'each with an ID.\n'
        '\n'
        '{documents}\n'
        '\n'
        'Query: "{query}"\n'
        '\n'
        'These documents were pre-selected as potentially relevant. Re-rank them '
        'and return the IDs of the {k} most relevant documents as a JSON array, '
        'most relevant first.\n'
        'Output ONLY the JSON array, nothing else. Example: [42, 17, 3, ...]'
    )

    def __init__(self, client: OpenRouterClient, model_config: ModelConfig):
        self.client = client
        self.config = model_config

    async def search(
        self,
        documents: list[Document],
        query: Query,
        k: int = 10,
        use_structured_output: bool = False,
        temperature: float | None = None,
    ) -> SearchResult:
        return await self._run(
            template=self.PROMPT_TEMPLATE,
            documents=documents,
            query=query,
            k=k,
            use_structured_output=use_structured_output,
            temperature=temperature,
            chunked=False,
        )

    async def rerank(
        self,
        candidates: list[Document],
        query: Query,
        k: int = 10,
        use_structured_output: bool = False,
        temperature: float | None = None,
    ) -> SearchResult:
        return await self._run(
            template=self.RERANK_TEMPLATE,
            documents=candidates,
            query=query,
            k=k,
            use_structured_output=use_structured_output,
            temperature=temperature,
            chunked=False,
        )

    async def search_chunked(
        self,
        documents: list[Document],
        query: Query,
        chunk_size: int = 100,
        k: int = 10,
        use_structured_output: bool = False,
        temperature: float | None = None,
    ) -> SearchResult:
        chunks = [
            documents[i : i + chunk_size]
            for i in range(0, len(documents), chunk_size)
        ]

        tasks = [
            self.search(
                chunk,
                query,
                k=k,
                use_structured_output=use_structured_output,
                temperature=temperature,
            )
            for chunk in chunks
        ]
        chunk_results: list[SearchResult] = list(await asyncio.gather(*tasks))

        # Merge retrieved IDs from all chunks, preserving first-seen order.
        seen: set[int] = set()
        merged_ids: list[int] = []
        for result in chunk_results:
            for doc_id in result.retrieved_ids:
                if doc_id not in seen:
                    seen.add(doc_id)
                    merged_ids.append(doc_id)

        # Build a lookup of original documents by ID for the rerank pass.
        doc_by_id = {doc.id: doc for doc in documents}
        candidate_docs = [doc_by_id[did] for did in merged_ids if did in doc_by_id]

        # Rerank the merged candidates.
        rerank_result = await self.rerank(
            candidate_docs,
            query,
            k=k,
            use_structured_output=use_structured_output,
            temperature=temperature,
        )

        # Aggregate costs across chunk passes + rerank pass.
        total_input_tokens = (
            sum(r.response.input_tokens for r in chunk_results)
            + rerank_result.response.input_tokens
        )
        total_output_tokens = (
            sum(r.response.output_tokens for r in chunk_results)
            + rerank_result.response.output_tokens
        )
        total_cost = (
            sum(r.response.cost for r in chunk_results)
            + rerank_result.response.cost
        )
        # Chunk searches ran in parallel, so take the max; rerank is sequential.
        max_chunk_latency = max(r.response.latency_ms for r in chunk_results)
        total_latency = max_chunk_latency + rerank_result.response.latency_ms

        aggregated_response = LLMResponse(
            content=rerank_result.response.content,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            latency_ms=total_latency,
            model=rerank_result.response.model,
            cost=total_cost,
        )

        return SearchResult(
            query_id=query.id,
            model=self.config.name,
            retrieved_ids=rerank_result.retrieved_ids,
            raw_response=rerank_result.raw_response,
            response=aggregated_response,
            reliability=rerank_result.reliability,
            quality_metrics=rerank_result.quality_metrics,
            used_structured_output=use_structured_output,
            used_chunking=True,
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _run(
        self,
        template: str,
        documents: list[Document],
        query: Query,
        k: int,
        use_structured_output: bool,
        temperature: float | None,
        chunked: bool,
    ) -> SearchResult:
        doc_text = format_for_prompt(documents)
        prompt = template.format(
            n=len(documents),
            documents=doc_text,
            query=query.text,
            k=k,
        )
        messages = [{"role": "user", "content": prompt}]

        response_format = None
        actually_used_structured = False
        if use_structured_output and self.config.supports_structured_output:
            response_format = STRUCTURED_OUTPUT_SCHEMA
            actually_used_structured = True

        response = await self.client.complete(
            model=self.config.openrouter_id,
            messages=messages,
            response_format=response_format,
            temperature=temperature,
            input_cost_per_million=self.config.input_cost_per_million,
            output_cost_per_million=self.config.output_cost_per_million,
        )

        parsed_ids = parse_llm_response(response.content)

        valid_range = (1, len(documents))
        # Use the actual document ID range rather than positional index count,
        # because in rerank / chunked scenarios the IDs may be non-contiguous.
        if documents:
            all_ids = [doc.id for doc in documents]
            valid_range = (min(all_ids), max(all_ids))

        reliability = evaluate_reliability(
            response.content, valid_range, expected_k=k
        )

        if parsed_ids is not None:
            retrieved_ids = parsed_ids
            relevant = set(query.relevant_doc_ids)
            quality_metrics = compute_all_metrics(retrieved_ids, relevant, k)
        else:
            retrieved_ids = []
            quality_metrics = dict(ZERO_METRICS)

        return SearchResult(
            query_id=query.id,
            model=self.config.name,
            retrieved_ids=retrieved_ids,
            raw_response=response.content,
            response=response,
            reliability=reliability,
            quality_metrics=quality_metrics,
            used_structured_output=actually_used_structured,
            used_chunking=chunked,
        )
