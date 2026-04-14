# Plan: LLM-as-Semantic-Search Evaluation

## Hypothesis

A high-context LLM (Gemini Flash, Claude Sonnet, etc.) can replace traditional vector search by loading all documents into its context window and returning the top-k most relevant ones. This would be the ultimate "JIT" search — zero preprocessing, zero embedding, just raw text in and ranked results out.

## What we're testing

1. **Quality**: Can an LLM match or beat our cascade (NDCG@10 = 0.956) and pgvector (0.974) when given all documents in context?
2. **Position bias**: Does accuracy degrade based on where relevant documents are placed in the context? (lost-in-the-middle problem)
3. **Cost/latency tradeoff**: Is this practical at $0.01-0.30 per query and 1-5s latency?
4. **Chunking mitigation**: If position bias is bad, does splitting docs into chunks and merging results fix it?

## Metrics (BEIR-aligned + LLM-specific)

| Metric | Type | Description |
|---|---|---|
| NDCG@10 | Quality (primary) | Rank-aware relevance score |
| Recall@10 | Quality | Did we find the relevant docs? |
| MRR@10 | Quality | Rank of the first relevant result |
| Precision@10 | Quality | Noise in the top 10 |
| Latency (p50, p95) | Efficiency | Wall-clock time per query |
| Cost per query | Efficiency | Input + output tokens x model pricing |
| Position bias score | LLM-specific | NDCG delta between best and worst doc placement |
| JSON parse rate | Reliability | % of responses that parse as valid JSON |
| Schema compliance rate | Reliability | % of parsed responses that match expected format (array of ints) |
| Hallucination rate | Reliability | % of returned IDs that don't exist in the input (e.g. returning doc ID 500 when there are only 400 docs) |
| ID duplication rate | Reliability | % of responses containing duplicate IDs |

### Note on reliability metrics

Traditional retrieval systems (embedding + vector store) are deterministic — they return real document IDs by construction. LLM-as-search is fundamentally different: the model generates IDs as text, which means it can:

1. **Fail to produce valid JSON** — prose explanation instead of array, trailing commas, markdown fencing
2. **Hallucinate IDs** — return document numbers that don't exist in the input
3. **Duplicate IDs** — return the same document multiple times
4. **Return wrong count** — return 7 results when asked for 10, or 15

These failure modes don't exist in vector search and aren't captured by standard BEIR/MTEB metrics. We need to measure them explicitly because a system with 0.95 NDCG but 20% hallucination rate is unusable.

### Structured output support

Some models support forced JSON schema output (Gemini via `response_mime_type`, OpenAI via `response_format`), which can eliminate parse failures. We should test both modes where available:

- **Unconstrained**: Just ask for JSON in the prompt, measure what comes back
- **Structured output**: Use the model's JSON mode / schema enforcement if supported

| Model | Structured output support |
|---|---|
| Gemini 2.0 Flash | Yes (`response_mime_type: application/json`) |
| Gemini 3.1 Flash Lite | Yes |
| Gemini 3 Flash | Yes |
| Claude Sonnet 4.6 | Partial (prefill trick, no native JSON mode via OpenRouter) |
| Gemini 3.1 Pro | Yes |

## Models to evaluate (via OpenRouter)

Selection criteria: mix of closed/open, frontier/small, cheap/expensive. All must support 100K+ context. No Llama models. Latest version of each model family only.

Models selected based on [OpenRouter rankings (April 2026)](https://openrouter.ai/rankings) and long-context benchmark data.

### Closed-source

| Model | OpenRouter ID | Input $/M | Cost/query (100K) | Context | Why |
|---|---|---|---|---|---|
| Claude Sonnet 4.6 | `anthropic/claude-sonnet-4.6` | $3.00 | ~$0.30 | 1M | Frontier. Best position-bias resilience per Chroma study. |
| GPT-5.4 | `openai/gpt-5.4` | $2.50 | ~$0.25 | 1M | Frontier. Latest OpenAI flagship. |
| Gemini 3.1 Pro | `google/gemini-3.1-pro-preview` | $2.00 | ~$0.20 | 1M | Frontier. Tied with Sonnet at 128K MRCR. Native structured output. |
| GPT-5.4 Nano | `openai/gpt-5.4-nano` | $0.20 | ~$0.02 | 400K | Small/fast. Cheapest OpenAI option. |
| Gemini 3.1 Flash Lite | `google/gemini-3.1-flash-lite-preview` | $0.25 | ~$0.025 | 1M | Small/fast. Latest Flash, cheapest Gemini with 1M context. |

### Open-source

| Model | OpenRouter ID | Input $/M | Cost/query (100K) | Context | Why |
|---|---|---|---|---|---|
| MiMo-V2-Pro | `xiaomi/mimo-v2-pro` | $1.00 | ~$0.10 | 1M | Frontier. #1 on OpenRouter by usage. "Approaching Opus 4.6." |
| DeepSeek V3.2 | `deepseek/deepseek-v3.2` | $0.26 | ~$0.026 | 164K | Frontier. "90% of GPT-5.4 quality at 1/50th cost." Sparse attention for long context. |
| Qwen3.6 Plus | `qwen/qwen3.6-plus` | $0.325 | ~$0.033 | 1M | Frontier. Latest Qwen flagship, 1M context. |
| Nemotron 3 Super | `nvidia/nemotron-3-super-120b-a12b:free` | Free | **$0** | 1M | Free. 120B MoE, 1M context. Great for cost-zero baseline. |
| Qwen3.5-Flash | `qwen/qwen3.5-flash` | $0.065 | ~$0.007 | 1M | Small/fast. Cheapest paid 1M-context model. |

### Summary

10 models across 4 categories. Estimated cost for full eval: ~$15-20.

| Category | Models | Cost range/query |
|---|---|---|
| Closed frontier | Claude Sonnet 4.6, GPT-5.4, Gemini 3.1 Pro | $0.20-0.30 |
| Closed small | GPT-5.4 Nano, Gemini 3.1 Flash Lite | $0.02-0.025 |
| Open frontier | MiMo-V2-Pro, DeepSeek V3.2, Qwen3.6 Plus | $0.026-0.10 |
| Open small/free | Nemotron 3 Super (free), Qwen3.5-Flash | $0-0.007 |

Notes:
- DeepSeek V3.2 has 164K context (not 1M). Fits 1000 tickets but may need chunking at larger scale.
- GPT-5.4 Nano has 400K context. Plenty for 1000 tickets.
- Nemotron 3 Super is free with rate limits (20 req/min, 200/day). Good enough for eval.

### Structured output

Use OpenRouter's structured output support where available to enforce valid JSON responses. This reduces hallucinated/malformed output and lets us isolate search quality from format compliance.

OpenRouter passes through the provider's native structured output via the `response_format` parameter:

```json
{
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "search_results",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {
          "results": {
            "type": "array",
            "items": { "type": "integer" }
          }
        },
        "required": ["results"]
      }
    }
  }
}
```

| Model | Structured output via OpenRouter |
|---|---|
| GPT-5.4 | Yes (`json_schema` with strict mode) |
| GPT-5.4 Nano | Yes |
| Gemini 3.1 Pro | Yes (`response_mime_type`) |
| Gemini 3.1 Flash Lite | Yes |
| Claude Sonnet 4.6 | Partial (prefill `[`, no native schema enforcement) |
| MiMo-V2-Pro | TBD — test during eval |
| DeepSeek V3.2 | TBD — test during eval |
| Qwen3.6 Plus | TBD — test during eval |
| Nemotron 3 Super | TBD — test during eval |
| Qwen3.5-Flash | TBD — test during eval |

For models without native structured output, we fall back to prompt-based JSON enforcement + retry on parse failure (up to 2 retries). Track the parse failure rate as a metric regardless.

## Dataset

Use the existing synthetic benchmark from `evals/dataset.py`:
- 400 documents (8 clusters x 50 docs), 24 queries with ground truth
- Also test at 1,000 docs (8 clusters x 125 docs) to stress-test context length

## Experiment design

### Experiment 1: Baseline LLM search (no position manipulation)

For each model, for each query:
1. Format all documents as a numbered list in the prompt
2. Ask the model to return top-10 most relevant document IDs as JSON
3. Measure NDCG@10, Recall@10, latency, cost, output validity

Prompt template:
```
You are a search engine. Below are {n} documents, each with an ID.

{documents formatted as: [1] document text\n[2] document text\n...}

Query: "{query}"

Return the IDs of the 10 most relevant documents as a JSON array, most relevant first.
Output ONLY the JSON array, nothing else. Example: [42, 17, 3, ...]
```

### Experiment 2: Position bias measurement

For each model, for each query, run 3 variants:
- **Relevant-at-start**: Place all relevant cluster docs at positions 1-50
- **Relevant-in-middle**: Place them at positions 175-225
- **Relevant-at-end**: Place them at positions 350-400

Compare NDCG@10 across the three placements. Position bias score = max(NDCG) - min(NDCG).

### Experiment 3: Chunked search (mitigation for position bias)

If position bias is significant (>0.10 NDCG delta):
1. Split 400 docs into 4 chunks of 100
2. Run LLM search on each chunk independently (parallel API calls)
3. Merge: union all top-10 results from each chunk (up to 40 candidates)
4. Final LLM rerank pass on the 40 merged candidates to get final top-10
5. Measure NDCG@10 of the merged results vs single-pass

### Experiment 4: Reliability and hallucination testing

For each model, across all queries:

**Parse reliability:**
- Run each query 3 times (temperature=0 if supported, default otherwise)
- Measure: JSON parse rate, schema compliance, consistency across runs

**Hallucination detection:**
- For each response, check every returned ID:
  - Is it a valid integer?
  - Is it within the document range [1, N]?
  - Is it a duplicate of another returned ID?
- Hallucination rate = (invalid IDs) / (total IDs returned)

**Structured output comparison (Gemini models only):**
- Run each query twice: once unconstrained, once with `response_mime_type: application/json`
- Compare parse rate, hallucination rate, and quality (NDCG) between modes
- This tells us whether structured output is a free fix or if it hurts quality

**Adversarial prompts:**
- Test queries that might confuse the model:
  - Very short ambiguous query: "update" (matches multiple clusters)
  - Query with numbers in it: "ticket #42 about billing" (will it return ID 42 regardless?)
  - Query that matches nothing: "quantum physics research" (should return low-confidence results, not hallucinated ones)

### Experiment 5: Hybrid — JIT cascade pre-filter + LLM rerank

Test the recommended architecture from the literature:
1. JIT cascade SPS pre-filter -> top 50 candidates (~15ms)
2. Feed 50 candidates to LLM for listwise reranking
3. Compare quality and latency vs full-context LLM search and vs cascade alone

## Implementation plan

### Step 1: Build the LLM search strategy

Create `src/jit_search/llm_search.py`:
- New strategy registered as `@JITSearch.register("llm")`
- Takes an OpenRouter API key and model ID as constructor params
- Formats documents into the prompt template
- Calls OpenRouter API, parses JSON response
- Handles retries on malformed JSON output
- Tracks token usage for cost calculation

### Step 2: Build the position bias evaluator

Create `evals/position_bias.py`:
- Takes a strategy, dataset, and list of position variants
- Shuffles documents according to each variant
- Runs the search and measures NDCG@10 per variant
- Reports position bias score per query and per model

### Step 3: Build the chunked search variant

Add chunked mode to the LLM search strategy:
- `chunk_size` parameter (default: 200 docs)
- Splits documents, runs parallel API calls, merges results
- Optional final rerank pass

### Step 4: Run the full evaluation

Create `evals/llm_search_benchmark.py`:
- Runs all 4 experiments
- Generates comparison table: LLM search vs cascade vs pgvector
- Saves results to `evals/llm_search_results.json`

### Step 5: Write up findings

Update `REPORT_v0.md` with LLM search results and recommendations.

## Success criteria

- LLM search achieves NDCG@10 > 0.90 on at least one model
- Position bias score < 0.10 on at least one model (or chunking mitigates it)
- Cost per query < $0.10 for a viable model
- Hallucination rate < 5% on viable models
- JSON parse rate > 95% (or 100% with structured output)
- Clear recommendation on when to use LLM search vs cascade vs pgvector

## Open questions

- Should the prompt include few-shot examples of correct ranking?
- Does asking the model to "think step by step" before ranking improve quality? (probably hurts latency and cost significantly)
- Does temperature=0 meaningfully improve output consistency and reduce hallucination?
- For chunked search, what's the optimal chunk size? (Test 100, 200, 500)
- Does structured output mode hurt quality? (Model may focus on format compliance over search quality)
- How do we handle the case where the model returns fewer than k results? (Count as partial success or failure?)
- Is 1-indexing or 0-indexing more natural for the model? (Could affect hallucination rate)
- For the hybrid approach, does the LLM reranker need to see the original documents or just snippets?
