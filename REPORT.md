# From JIT Indexing to Zero-Index Search: Can LLMs Replace Vector Retrieval?

## 1. Problem Statement

Semantic search typically requires a preprocessing pipeline: embed documents, build an index (HNSW, IVF), then query it. This works well for static corpora queried repeatedly, but breaks down in dynamic, one-off scenarios:

- An agent pulls data from multiple APIs and needs to search it once before discarding
- A support tool ingests a customer's recent tickets to find patterns
- A workflow fetches diverse sources (Slack messages, docs, CRM records) and searches across them

In these cases, the traditional pipeline is wasteful. You spend seconds or minutes building an index you'll use once. The amortization math doesn't work.

We explored two approaches to this problem:

1. **JIT Semantic Search** — build the index on the fly, as fast as possible
2. **LLM-as-Search** — skip the index entirely, load all documents into an LLM's context window and ask it to rank them

This report covers both, what we learned, and when each approach makes sense.

---

## 2. JIT Semantic Search: Fast Indexing, Real Results

### 2.1 The Approach

The [jit-semantic-search](../jit-semantic-search/) project implements semantic search with zero preprocessing by building lightweight retrieval structures at query time. The core innovation is a two-stage **cascade** strategy:

1. **Stage 1 — SPS pre-filter (15ms):** A learned linear projection maps TF-IDF features into embedding space, producing approximate semantic scores without running a neural model. Combined with BM25 in a 30/70 hybrid, this selects the top 50 candidates.

2. **Stage 2 — Neural rerank (~200ms):** A bi-encoder (BGE-small-en-v1.5 via ONNX) embeds and reranks only the 50 candidates, not the full corpus.

The result: **semantic search quality at sub-second latency with zero preprocessing.**

### 2.2 Results (Synthetic Benchmark, 400 docs)

| Strategy | NDCG@10 | Latency (p50) | Preprocessing |
|---|---|---|---|
| Neural (full corpus) | 0.974 | 3,208ms | 0s |
| **Cascade (SPS + neural)** | **0.903** | **353ms** | **0s** |
| Projection (SPS only) | 0.748 | 15ms | 0s |
| BM25 (lexical) | 0.689 | 0.4ms | 0s |
| pgvector (HNSW) | 0.974 | 23ms | 11.9s |

The cascade achieves **93% of full neural quality at 9x the speed**. At 10K documents, it maintains 0.917 NDCG in ~1 second — while pgvector needs 356 seconds of preprocessing before its first query.

### 2.3 The Limitations

Despite strong results, JIT search has two persistent costs:

**Warm start problem.** The ONNX embedding model takes 2-5 seconds to load on first use. Subsequent queries reuse the warm model, but the first query in a session pays this tax. For truly one-off searches, this is significant.

**It still builds an index.** JIT search is faster than traditional pipelines, but it's still computing TF-IDF matrices, running projections, and embedding candidates. The cascade is a lightweight index, but it's an index nonetheless. At 10K documents, the search itself takes ~1 second — fast, but not free.

**It's local-only.** The ONNX model runs on the local machine. This means CPU-bound inference, no GPU acceleration in typical deployment, and the embedding model must be installed.

These limitations raised a question: what if we could skip the index entirely?

---

## 3. LLM-as-Search: The Zero-Index Hypothesis

### 3.1 The Idea

Modern LLMs have context windows of 1M+ tokens. A typical support ticket is ~135 tokens. That means a single API call could hold ~7,000 documents. What if we just... put all the documents in the prompt and asked the LLM to find the relevant ones?

```
You are a search engine. Below are 400 documents, each with an ID.

[1] I can't log into my account after the weekend...
[2] The office WiFi keeps dropping every few minutes...
...
[400] I noticed a double charge on our invoice...

Query: "user locked out of account"

Return the IDs of the 10 most relevant documents as a JSON array, 
most relevant first.
```

This is the ultimate JIT search: zero preprocessing, zero embedding, zero index. Just raw text in, ranked results out.

The tradeoffs are obvious: it costs money per query (API calls aren't free), it's slower (network round-trip + LLM inference), and the LLM might hallucinate document IDs that don't exist. But if the quality is good enough, the simplicity is compelling.

### 3.2 What We Tested

We evaluated 10 LLMs across 5 experiments using the **CQADupstack** dataset from the BEIR benchmark — real StackExchange questions from the Android forum, with human-annotated relevance judgments.

**Models tested** (via OpenRouter):

| Category | Models |
|---|---|
| Closed frontier | Claude Sonnet 4.6, GPT-5.4, Gemini 3.1 Pro |
| Closed small | GPT-5.4 Nano, Gemini 3.1 Flash Lite |
| Open frontier | MiMo-V2-Pro, DeepSeek V3.2, Qwen3.6 Plus |
| Open small/free | Nemotron 3 Super, Qwen3.5-Flash |

**Experiments:**

1. **Baseline** — standard full-context search, 400 documents, top-10 retrieval
2. **Position bias** — place relevant documents at start/middle/end to measure the "lost-in-the-middle" effect
3. **Chunked search** — split documents into 4 chunks, search each, merge and rerank
4. **Reliability** — JSON parse rate, hallucinated IDs, duplicate IDs, consistency across runs
5. **Hybrid** — keyword pre-filter to 50 candidates, then LLM rerank

**Dataset:** CQADupstack/android — 400 documents sampled from 23K, 50 queries with ground truth, ~54K input tokens per query (~5% context fill for 1M-context models).

---

## 4. LLM-as-Search Results

### 4.1 Baseline Quality

| Model | NDCG@10 | Recall@10 | Latency | Cost/query |
|---|---|---|---|---|
| Qwen3.6 Plus | **0.960** | **0.980** | 80.8s | $0.024 |
| Claude Sonnet 4.6 | 0.944 | 0.978 | 3.2s | $0.186 |
| GPT-5.4 | 0.943 | 0.964 | 1.7s | $0.141 |
| Gemini 3.1 Flash Lite | 0.941 | 0.968 | 1.5s | $0.014 |
| GPT-5.4 Nano | 0.889 | 0.892 | 1.1s | $0.010 |
| DeepSeek V3.2 | ~0.94* | 0.944 | 12.7s | $0.014 |
| Gemini 3.1 Pro | 0.555 | 0.548 | 9.6s | $0.128 |

*DeepSeek score corrected — raw output was inflated by duplicate IDs.

**The top 4 models all exceed 0.94 NDCG@10.** This is remarkable — they match or exceed the JIT cascade (0.903) and approach the full neural baseline (0.974) from the prior project, despite using a completely different mechanism and a harder, real-world dataset.

Three models failed due to integration issues: MiMo-V2-Pro returned null content (reasoning model output format), Qwen3.5-Flash got HTTP 400 errors (likely model ID change), and Nemotron 3 Super was rate-limited on the free tier.

### 4.2 Position Bias

The "lost-in-the-middle" problem: do LLMs miss relevant documents placed in the middle of a long context?

| Model | Bias Score | Significant? |
|---|---|---|
| Gemini 3.1 Flash Lite | **0.058** | No |
| Claude Sonnet 4.6 | 0.064 | No |
| GPT-5.4 | 0.075 | No |
| GPT-5.4 Nano | 0.153 | Yes |
| Gemini 3.1 Pro | 0.420 | Yes |
| DeepSeek V3.2 | 0.629 | Yes |

Bias score = max(NDCG) - min(NDCG) across start/middle/end placement. Scores above 0.10 indicate significant sensitivity.

The top 3 models show **minimal position bias** — they find relevant documents regardless of placement. This is at ~5% context fill; bias would likely increase at higher fill ratios. Smaller and cheaper models (Nano, DeepSeek) show meaningful degradation when relevant documents are buried in the middle.

### 4.3 Reliability

A failure mode unique to LLM-as-search: the model generates document IDs as text, so it can hallucinate IDs that don't exist, produce malformed JSON, or return duplicates.

| Model | JSON Parse Rate | Hallucination Rate |
|---|---|---|
| Claude Sonnet 4.6 | 100% | 0.0% |
| GPT-5.4 | 100% | 0.0% |
| Gemini 3.1 Flash Lite | 100% | 0.0% |
| GPT-5.4 Nano | 100% | 0.3% |
| DeepSeek V3.2 | 93.7% | 0.1% |

Every model above 0.90 NDCG also achieves perfect or near-perfect reliability. This was tested without structured output enforcement — just a prompt asking for JSON. The feared failure modes (hallucinated IDs, malformed output) are negligible on good models.

### 4.4 Hybrid: Pre-filter + LLM Rerank

We tested whether a cheap keyword pre-filter (top 50 by word overlap) followed by LLM reranking could reduce cost while maintaining quality.

| Model | Full-Context NDCG | Hybrid NDCG | Prefilter Recall |
|---|---|---|---|
| Claude Sonnet 4.6 | 0.944 | 0.634 | 0.655 |
| GPT-5.4 | 0.943 | 0.646 | 0.655 |
| Gemini Flash Lite | 0.941 | 0.696 | 0.700 |

**The hybrid approach fails badly** — a 0.25+ NDCG drop across all models. The bottleneck is the keyword pre-filter, which only achieves 65-70% recall. ~30% of relevant documents are discarded before the LLM ever sees them. A better pre-filter (BM25, or even the SPS projection from our JIT project) would likely close this gap.

---

## 5. Comparison: JIT Cascade vs. LLM-as-Search

| Dimension | JIT Cascade | LLM-as-Search (Flash Lite) | LLM-as-Search (Claude) |
|---|---|---|---|
| **NDCG@10** | 0.903 | 0.941 | 0.944 |
| **Latency** | 353ms | 1,500ms | 3,200ms |
| **Cost/query** | ~$0 (local compute) | $0.014 | $0.186 |
| **Preprocessing** | 0s | 0s | 0s |
| **Warm start** | 2-5s (model load) | 0s | 0s |
| **Position bias** | N/A (deterministic) | 0.058 | 0.064 |
| **Hallucination risk** | None | 0% (empirical) | 0% (empirical) |
| **Max corpus size** | 10K+ (tested) | ~7K docs at 1M context | ~7K docs at 1M context |
| **Infrastructure** | Local ONNX runtime | API call | API call |
| **Offline capable** | Yes | No | No |

### Quality

LLM-as-search **wins on quality** by a meaningful margin: 0.941 vs 0.903 NDCG. The LLM understands semantic nuance that a two-stage cascade with a linear projection cannot capture. The gap narrows against the full neural baseline (0.974), but the LLM achieves this without any embedding model.

Note: the datasets differ — JIT was evaluated on a synthetic benchmark while LLM-as-search used CQADupstack (BEIR). Direct NDCG comparison should be interpreted cautiously, though both are retrieval tasks of similar difficulty.

### Latency

JIT cascade **wins on latency**: 353ms vs 1,500ms for the fastest competitive LLM. For real-time applications (autocomplete, instant search), this matters. For batch processing or async workflows, 1.5 seconds is acceptable.

### Cost

JIT cascade runs locally for free. LLM-as-search costs $0.01-0.19 per query. At 1,000 queries/day, that's $10-190/day. Whether this matters depends entirely on the use case.

### Simplicity

LLM-as-search **wins decisively on simplicity**: no model to install, no ONNX runtime, no warm start, no TF-IDF matrices, no projection weights. It's an HTTP request. The entire "search engine" is a prompt template.

---

## 6. When to Use What

| Scenario | Best Approach | Why |
|---|---|---|
| One-off search, <1K docs, latency flexible | **LLM-as-search** (Flash Lite) | Highest quality, zero setup, $0.014/query |
| Real-time search, <100ms budget | **JIT cascade** | 353ms with warm model, free |
| Offline / air-gapped | **JIT cascade** | No API dependency |
| Agent workflow, dynamic data | **LLM-as-search** | No warm start, no local model, just an API call |
| Repeated queries, static corpus | **pgvector / HNSW** | Amortizes index cost after 50+ queries |
| Large corpus, >10K docs | **JIT cascade** or **chunked LLM** | LLM context limits; cascade scales to 10K+ |
| Budget-sensitive, high volume | **JIT cascade** | Free vs $0.014/query adds up |
| Maximum quality, cost no object | **LLM-as-search** (Qwen Plus) | 0.960 NDCG, but 80s latency |

---

## 7. Findings and Takeaways

### LLMs are surprisingly good at search.

The top models (0.94+ NDCG) match or exceed traditional retrieval systems on a real BEIR benchmark. They handle the task with zero fine-tuning — just a prompt. Position bias is minimal on good models. Hallucination is negligible. JSON output is reliable without structured output enforcement.

### The frontier tax is real but unnecessary.

Claude Sonnet 4.6 ($0.186/query) and GPT-5.4 ($0.141/query) deliver 0.944 and 0.943 NDCG respectively. Gemini Flash Lite delivers 0.941 at $0.014/query — 13x cheaper, equivalent quality, lower position bias. For this task, the small model wins.

### JIT indexing still has a role.

LLM-as-search doesn't obsolete JIT cascade — it complements it. The cascade is faster (353ms vs 1.5s), free, offline-capable, and deterministic. For latency-sensitive or cost-sensitive applications, it remains the better choice. The LLM approach trades latency and cost for simplicity and slightly higher quality.

### The warm start problem is real, and LLMs solve it.

The JIT cascade's 2-5 second model cold start is a genuine friction point for one-off searches. LLM-as-search has zero warm start — the "model" is always ready on the other end of an API call. For agentic workflows where search is infrequent and unpredictable, this is a meaningful advantage.

### Hybrid approaches need better pre-filters.

Our keyword pre-filter + LLM rerank experiment failed (0.25 NDCG drop) because simple word overlap only achieves 65-70% recall. The obvious next step: use the JIT cascade's SPS pre-filter (which achieves much higher recall at 15ms) to feed candidates to an LLM reranker. This could combine the best of both worlds — cascade-quality pre-filtering with LLM-quality reranking — at a fraction of the full-context cost.

### Context fill matters — and we barely tested it.

At ~54K tokens (5% of 1M context), we're not stress-testing these models. The real question is whether LLM-as-search holds up at 80-90% fill with thousands of documents. Position bias will likely worsen. Latency will increase. Cost will scale linearly. This is the most important open question.

---

## 8. Methodology Notes

**JIT Semantic Search evaluation:**
- Dataset: 400 synthetic support tickets, 8 clusters, 24 queries
- Hardware: Apple Silicon (M-series), CPU-only
- Metrics: BEIR-aligned (NDCG@10, Recall, MRR, Precision)
- 3 runs per query, averaged

**LLM-as-Search evaluation:**
- Dataset: CQADupstack/android (BEIR benchmark), 400 docs sampled from 23K, 50 queries
- Models: 10 models via OpenRouter API
- Experiments: baseline, position bias (3 placements), chunked (4x100), reliability (3 runs + adversarial), hybrid (keyword top-50 + rerank)
- Metrics: NDCG@10, Recall@10, position bias score, JSON parse rate, hallucination rate
- Total evaluation cost: ~$139

**Limitations:**
- Different datasets between JIT and LLM evaluations (synthetic vs BEIR) — NDCG comparisons are directional, not exact
- Low context fill (5%) doesn't test long-context performance
- Single domain (Android support) — results may not generalize
- 3 of 10 LLMs had integration issues unrelated to search quality
- No structured output testing — may improve reliability for weaker models

---

## Appendix: Model Configuration

All LLM evaluations used OpenRouter with the following models:

| Model | OpenRouter ID | Input $/M | Context |
|---|---|---|---|
| Claude Sonnet 4.6 | anthropic/claude-sonnet-4.6 | $3.00 | 1M |
| GPT-5.4 | openai/gpt-5.4 | $2.50 | 1M |
| Gemini 3.1 Pro | google/gemini-3.1-pro-preview | $2.00 | 1M |
| GPT-5.4 Nano | openai/gpt-5.4-nano | $0.20 | 400K |
| Gemini 3.1 Flash Lite | google/gemini-3.1-flash-lite-preview | $0.25 | 1M |
| MiMo-V2-Pro | xiaomi/mimo-v2-pro | $1.00 | 1M |
| DeepSeek V3.2 | deepseek/deepseek-v3.2 | $0.26 | 164K |
| Qwen3.6 Plus | qwen/qwen3.6-plus | $0.325 | 1M |
| Nemotron 3 Super | nvidia/nemotron-3-super-120b-a12b:free | Free | 1M |
| Qwen3.5-Flash | qwen/qwen3.5-flash | $0.065 | 1M |

Prompt template:
```
You are a search engine. Below are {n} documents, each with an ID.

{documents formatted as: [1] text\n[2] text\n...}

Query: "{query}"

Return the IDs of the 10 most relevant documents as a JSON array,
most relevant first.
Output ONLY the JSON array, nothing else. Example: [42, 17, 3, ...]
```
