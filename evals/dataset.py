"""Load CQADupstack (BEIR benchmark) from HuggingFace for LLM-as-search evaluation."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from datasets import load_dataset


@dataclass
class Document:
    id: int  # 1-indexed position in sampled subset
    text: str
    cluster: str  # subdomain name (e.g., "android")


@dataclass
class Query:
    id: int
    text: str
    relevant_doc_ids: list[int]  # doc IDs in our subset (1-indexed)
    cluster: str  # subdomain name


@dataclass
class Dataset:
    documents: list[Document]
    queries: list[Query]
    name: str


AVAILABLE_SUBDOMAINS = [
    "android", "english", "gaming", "gis", "mathematica",
    "physics", "programmers", "stats", "tex", "unix",
    "webmasters", "wordpress",
]

# Module-level cache to avoid repeated load_dataset calls within a session.
_dataset_cache: dict[str, dict] = {}
_qrels_cache: dict[str, object] = {}


def _load_qrels() -> list[dict]:
    """Load qrels from local cache if available, otherwise from HuggingFace."""
    if "all" in _qrels_cache:
        return _qrels_cache["all"]

    local_path = Path(__file__).parent / "cqadupstack_qrels.json"
    if local_path.exists():
        import json
        with open(local_path) as f:
            rows = json.load(f)
        _qrels_cache["all"] = rows
        return rows

    qrels_ds = load_dataset("BeIR/cqadupstack-qrels", split="test")
    rows = [{"query-id": r["query-id"], "corpus-id": r["corpus-id"], "score": r["score"]} for r in qrels_ds]
    _qrels_cache["all"] = rows
    return rows


def _load_raw(subdomain: str) -> dict:
    if subdomain not in _dataset_cache:
        import json as _json
        evals_dir = Path(__file__).parent

        # Try local cache first (avoids HF download hangs in background processes)
        corpus_path = evals_dir / f"cqadupstack_{subdomain}_corpus.json"
        queries_path = evals_dir / f"cqadupstack_{subdomain}_queries.json"

        if corpus_path.exists() and queries_path.exists():
            with open(corpus_path) as f:
                corpus = _json.load(f)
            with open(queries_path) as f:
                queries = _json.load(f)
        else:
            corpus = list(load_dataset("BeIR/cqadupstack", subdomain, split="corpus"))
            queries = list(load_dataset("BeIR/cqadupstack", subdomain, split="queries"))

        qrels = _load_qrels()
        _dataset_cache[subdomain] = {
            "corpus": corpus,
            "queries": queries,
            "qrels": qrels,
        }
    return _dataset_cache[subdomain]


def load_cqadupstack(
    subdomain: str = "android",
    max_docs: int = 400,
    max_queries: int = 50,
    seed: int = 42,
) -> Dataset:
    rng = random.Random(seed)
    raw = _load_raw(subdomain)

    corpus = raw["corpus"]
    queries_ds = raw["queries"]
    qrels_ds = raw["qrels"]

    # Build corpus lookup: corpus_id -> {title, text}
    corpus_lookup: dict[str, dict[str, str]] = {}
    for row in corpus:
        corpus_lookup[row["_id"]] = {"title": row["title"], "text": row["text"]}

    # Build query lookup: query_id -> text
    query_lookup: dict[str, str] = {}
    for row in queries_ds:
        query_lookup[row["_id"]] = row["text"]

    # Build qrel mapping: query_id -> set of relevant corpus_ids (score > 0).
    # Qrels use integer IDs; corpus/queries use string IDs, so convert.
    # Filter to only this subdomain's query IDs.
    qrel_map: dict[str, set[str]] = {}
    for row in qrels_ds:
        if row["score"] > 0:
            qid = str(row["query-id"])
            cid = str(row["corpus-id"])
            if qid in query_lookup:
                if qid not in qrel_map:
                    qrel_map[qid] = set()
                qrel_map[qid].add(cid)

    # Filter to queries that have at least 1 relevant doc in the corpus
    eligible_query_ids = [
        qid for qid, rel_cids in qrel_map.items()
        if any(cid in corpus_lookup for cid in rel_cids)
    ]

    # Sample queries
    n_queries = min(max_queries, len(eligible_query_ids))
    sampled_query_ids = rng.sample(eligible_query_ids, n_queries)

    # Collect all corpus_ids relevant to any selected query
    relevant_corpus_ids: set[str] = set()
    for qid in sampled_query_ids:
        for cid in qrel_map[qid]:
            if cid in corpus_lookup:
                relevant_corpus_ids.add(cid)

    # Fill remaining doc slots with random non-relevant docs
    all_corpus_ids = set(corpus_lookup.keys())
    non_relevant_ids = list(all_corpus_ids - relevant_corpus_ids)
    rng.shuffle(non_relevant_ids)

    remaining_slots = max(0, max_docs - len(relevant_corpus_ids))
    filler_ids = non_relevant_ids[:remaining_slots]

    # Final set of corpus IDs
    selected_corpus_ids = list(relevant_corpus_ids) + filler_ids
    rng.shuffle(selected_corpus_ids)

    # Build documents with 1-indexed IDs
    corpus_id_to_doc_id: dict[str, int] = {}
    documents: list[Document] = []
    for idx, cid in enumerate(selected_corpus_ids):
        doc_id = idx + 1
        corpus_id_to_doc_id[cid] = doc_id
        entry = corpus_lookup[cid]
        title = entry["title"].strip() if entry["title"] else ""
        text = entry["text"].strip() if entry["text"] else ""
        combined = f"{title}\n{text}" if title else text
        documents.append(Document(id=doc_id, text=combined, cluster=subdomain))

    # Build queries with mapped doc IDs
    built_queries: list[Query] = []
    total_relevant = 0
    for q_idx, qid in enumerate(sampled_query_ids):
        mapped_ids = [
            corpus_id_to_doc_id[cid]
            for cid in qrel_map[qid]
            if cid in corpus_id_to_doc_id
        ]
        if not mapped_ids:
            continue
        total_relevant += len(mapped_ids)
        built_queries.append(Query(
            id=q_idx + 1,
            text=query_lookup[qid],
            relevant_doc_ids=sorted(mapped_ids),
            cluster=subdomain,
        ))

    name = f"cqadupstack-{subdomain}-{len(documents)}doc"
    print(
        f"Loaded CQADupstack/{subdomain}: {len(documents)} docs, "
        f"{len(built_queries)} queries ({total_relevant} total relevant docs)"
    )
    return Dataset(documents=documents, queries=built_queries, name=name)


# ---------------------------------------------------------------------------
# Convenience loaders
# ---------------------------------------------------------------------------

def load_standard_400(subdomain: str = "android") -> Dataset:
    return load_cqadupstack(subdomain=subdomain, max_docs=400, max_queries=50)


def load_standard_1000(subdomain: str = "android") -> Dataset:
    return load_cqadupstack(subdomain=subdomain, max_docs=1000, max_queries=50)


# ---------------------------------------------------------------------------
# Prompt formatting
# ---------------------------------------------------------------------------

def format_for_prompt(documents: list[Document]) -> str:
    lines = [f"[{doc.id}] {doc.text}" for doc in documents]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Shuffle with controlled placement (for position-bias experiments)
# ---------------------------------------------------------------------------

def shuffle_with_placement(
    documents: list[Document],
    relevant_ids: set[int],
    placement: str,
    seed: int = 42,
) -> list[Document]:
    """Re-order documents so relevant docs appear at the target position.

    Separates docs into relevant (id in relevant_ids) and others.
    Places relevant docs at start/middle/end.
    Re-assigns 1-indexed IDs based on new position.
    Returns new Document objects (doesn't mutate originals).
    """
    if placement not in ("start", "middle", "end"):
        raise ValueError(f"placement must be 'start', 'middle', or 'end', got {placement!r}")

    rng = random.Random(seed)

    relevant = [d for d in documents if d.id in relevant_ids]
    others = [d for d in documents if d.id not in relevant_ids]

    rng.shuffle(relevant)
    rng.shuffle(others)

    if placement == "start":
        ordered = relevant + others
    elif placement == "end":
        ordered = others + relevant
    else:  # middle
        mid = len(others) // 2
        ordered = others[:mid] + relevant + others[mid:]

    return [
        Document(id=idx + 1, text=doc.text, cluster=doc.cluster)
        for idx, doc in enumerate(ordered)
    ]
