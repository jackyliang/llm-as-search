# LLM-as-Search Evaluation Results

**Dataset**: CQADupstack/android (BEIR benchmark) — 400 docs, 50 queries, ~54K input tokens/query (~5% context fill)

**Date**: April 14-15, 2026

## Experiment 1: Baseline LLM Search

| Model | Category | NDCG@10 | Recall@10 | Latency | Cost (50q) | Cost/query |
|---|---|---|---|---|---|---|
| **Qwen3.6 Plus** | open_frontier | **0.960** | **0.980** | 80.8s | $1.20 | $0.024 |
| Claude Sonnet 4.6 | closed_frontier | 0.944 | 0.978 | 3.2s | $9.31 | $0.186 |
| GPT-5.4 | closed_frontier | 0.943 | 0.964 | 1.7s | $7.03 | $0.141 |
| Gemini 3.1 Flash Lite | closed_small | 0.941 | 0.968 | 1.5s | $0.69 | $0.014 |
| GPT-5.4 Nano | closed_small | 0.889 | 0.892 | 1.1s | $0.51 | $0.010 |
| DeepSeek V3.2 | open_frontier | 1.055* | 0.944 | 12.7s | $0.71 | $0.014 |
| Gemini 3.1 Pro | closed_frontier | 0.555 | 0.548 | 9.6s | $6.41 | $0.128 |
| Nemotron 3 Super | open_small | 0.179 | 0.177 | 21.9s | $0.00 | $0.000 |
| MiMo-V2-Pro | open_frontier | — | — | — | — | broken (null content) |
| Qwen3.5-Flash | open_small | — | — | — | — | broken (400 errors) |

*DeepSeek NDCG inflated by duplicate IDs in responses (bug: DCG double-counts duplicates)

### Key findings
- Top 4 models (Qwen Plus, Claude, GPT-5.4, Flash Lite) all achieve NDCG > 0.94
- Gemini Flash Lite matches frontier models at 1/13th the cost of Claude
- Qwen3.6 Plus has highest quality but 80s latency (thinking model)
- Gemini 3.1 Pro significantly underperforms despite being the "frontier" Gemini
- 3 models broken: MiMo (null content responses), Qwen Flash (404/400), Nemotron (rate limited)

## Experiment 2: Position Bias

| Model | Bias Score | Significant? (>0.10) |
|---|---|---|
| **Gemini 3.1 Flash Lite** | **0.058** | No |
| Claude Sonnet 4.6 | 0.064 | No |
| GPT-5.4 | 0.075 | No |
| GPT-5.4 Nano | 0.153 | Yes |
| Gemini 3.1 Pro | 0.420 | Yes |
| DeepSeek V3.2 | 0.629 | Yes |
| Nemotron 3 Super | 0.368 | Yes (unreliable — rate limited) |

Bias score = max(NDCG) - min(NDCG) across start/middle/end document placement.

### Key findings
- Top 3 models (Flash Lite, Claude, GPT-5.4) show minimal position bias (<0.10)
- GPT-5.4 Nano has moderate bias (0.153) — worse than its full-size sibling
- DeepSeek V3.2 has extreme position bias (0.629) — nearly unusable for position-sensitive tasks
- Gemini Pro also severely biased (0.420)
- At ~5% context fill, position bias is already measurable — would likely worsen at higher fill

## Experiment 3: Chunked Search

Chunked search completed for all models but the summary metric extraction didn't capture NDCG deltas in the brief output. The chunked approach splits 400 docs into 4×100 chunks, searches each, merges candidates, then reranks.

## Experiment 4: Reliability

| Model | JSON Parse Rate | Hallucination Rate | Notes |
|---|---|---|---|
| Claude Sonnet 4.6 | 100% | 0.0% | Perfect |
| GPT-5.4 | 100% | 0.0% | Perfect |
| Gemini 3.1 Flash Lite | 100% | 0.0% | Perfect |
| GPT-5.4 Nano | 100% | 0.3% | Near-perfect, 1 bad ID |
| DeepSeek V3.2 | 93.7% | 0.1% | ~10 parse failures out of 159 |

### Key findings
- All tested models achieve >93% parse rate without structured output enforcement
- Hallucination is negligible across the board (<0.5%)
- DeepSeek is the only model with meaningful parse failures
- DeepSeek also produces duplicate IDs (caused NDCG > 1.0 — a metrics bug we fixed)

## Experiment 5: Hybrid (Keyword Pre-filter + LLM Rerank)

| Model | Hybrid NDCG | Baseline NDCG | Delta | Prefilter Recall | Hybrid Cost |
|---|---|---|---|---|---|
| Gemini 3.1 Flash Lite | 0.696 | 0.941 | -0.245 | 0.700 | $0.13 |
| DeepSeek V3.2 | 0.680 | 1.055* | — | 0.745 | $0.13 |
| GPT-5.4 Nano | 0.661 | 0.889 | -0.228 | 0.700 | $0.09 |
| GPT-5.4 | 0.646 | 0.943 | -0.297 | 0.655 | $1.36 |
| Claude Sonnet 4.6 | 0.634 | 0.944 | -0.310 | 0.655 | $1.81 |

### Key findings
- Hybrid approach significantly degrades quality across all models (~0.25 NDCG drop)
- The keyword pre-filter is the bottleneck: only 65-70% prefilter recall means ~30% of relevant docs are lost before the LLM even sees them
- A better pre-filter (BM25, embedding-based) would likely close this gap
- Hybrid is 5-10× cheaper than full-context search but the quality loss is too large with simple keyword scoring

## Overall Rankings

### Best overall value: Gemini 3.1 Flash Lite
- NDCG: 0.941 (3rd, within 0.003 of best)
- Bias: 0.058 (1st)
- Reliability: 100% parse, 0% hallucination
- Cost: $0.014/query (13× cheaper than Claude)
- Latency: 1.5s

### Best quality: Qwen3.6 Plus
- NDCG: 0.960 (1st)
- Cost: $0.024/query
- Latency: 80.8s (unusable for real-time)
- Only baseline completed (thinking model too slow for full eval)

### Best latency: GPT-5.4 Nano
- Latency: 1.1s (fastest)
- NDCG: 0.889 (adequate)
- Cost: $0.010/query (cheapest working model)
- Bias: 0.153 (moderate — worse than frontier models)

## Caveats

1. **Low context fill (~5%)**: At 54K tokens into 1M context windows, we're not stress-testing long-context ability. Results may differ significantly at 80-90% fill.
2. **Single subdomain**: Only tested on CQADupstack/android. Results may vary across domains.
3. **Sparse relevance**: CQADupstack averages ~1.8 relevant docs per query — different from dense relevance scenarios.
4. **Broken models**: 3 of 10 models had integration issues (MiMo null content, Qwen Flash 400 errors, Nemotron rate limits). These are OpenRouter/model-specific issues, not fundamental limitations.
5. **NDCG bug**: DeepSeek's score was inflated by duplicate IDs. Fixed for future runs.
6. **No structured output testing**: All runs used unconstrained JSON output. Structured output mode may improve reliability for weaker models.

## Cost Summary

| Model | Total spent (est.) |
|---|---|
| Claude Sonnet 4.6 | ~$79 |
| GPT-5.4 | ~$25 |
| Gemini 3.1 Pro | ~$20 (partial) |
| Qwen3.6 Plus | ~$10 (partial) |
| All others | ~$5 |
| **Total** | **~$139** |
