#!/usr/bin/env python3
"""Deterministic hybrid retrieval & latency benchmark for APEX Memory SDK.

Evaluates Recall@1, Recall@3, Mean Reciprocal Rank (MRR), and median query
latency across:
  1. Subword vector cosine similarity (semantic/typo-tolerant signal)
  2. BM25 lexical scoring (exact-term/rare-identifier signal)
  3. Reciprocal Rank Fusion hybrid search (VectorStore.search_hybrid)
  4. Associative recall with Hebbian synaptic co-activation expansion

Zero external dependencies: pure Python stdlib + SQLite3.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import Any

from apex_memory.substrate.vector_store import VectorStore
from apex_memory.synapse.hebbian import HebbianNetwork
from apex_memory.synapse.network import AssociativeRecallEngine

CORPUS: list[tuple[str, str, list[str]]] = [
    (
        "MEM-KV-01",
        "Apple Neural Engine hybrid KV cache packs cold tokens into 4-bit nibbles while preserving attention sink tokens in FP16 for high SNR.",
        ["quantization", "ane", "kv-cache"],
    ),
    (
        "MEM-SQL-02",
        "SQLite write-ahead logging mode enables concurrent readers alongside a single writer without blocking checkpoint commits.",
        ["sqlite", "storage", "concurrency"],
    ),
    (
        "MEM-RRF-03",
        "Reciprocal Rank Fusion merges BM25 lexical rankings with dense cosine similarity using dampened reciprocal rank sums.",
        ["retrieval", "rrf", "search"],
    ),
    (
        "MEM-HEB-04",
        "Hebbian synaptic reinforcement increments edge weights when co-activated memories fire together and decays stale links exponentially.",
        ["synapse", "hebbian", "memory"],
    ),
    (
        "MEM-MCP-05",
        "Model Context Protocol stdio transport exchanges newline-delimited JSON-RPC 2.0 tool calls and structured responses.",
        ["mcp", "jsonrpc", "protocol"],
    ),
    (
        "MEM-SHARD-06",
        "Episodic memory consolidator serializes vectors, synaptic weights, and directed knowledge graph triples into SHA-256 hashed shards.",
        ["federation", "shard", "integrity"],
    ),
    (
        "MEM-RAFT-07",
        "Distributed consensus nodes elect a leader using randomized election timeouts and replicate append-only state machine logs.",
        ["consensus", "raft", "distributed"],
    ),
    (
        "MEM-WASM-08",
        "Sandboxed edge workers isolate untrusted plugin code with strict linear memory bounds and deterministic fuel metering.",
        ["sandbox", "wasm", "security"],
    ),
    (
        "MEM-OBS-09",
        "Structured OpenTelemetry trace spans propagate W3C traceparent headers across asynchronous microservice RPC boundaries.",
        ["observability", "tracing", "telemetry"],
    ),
    (
        "MEM-CI-10",
        "Goal-Bridge verification gates require an exit-0 shell command and append SHA-256 sealed receipts before promoting releases.",
        ["ci", "verification", "quality"],
    ),
    (
        "MEM-GRAPH-11",
        "Directed knowledge graph traversal computes shortest multi-hop paths and bounded k-hop subgraphs over typed entities.",
        ["graph", "traversal", "bfs"],
    ),
    (
        "MEM-PERF-12",
        "Three-run baseline median benchmarking with regression guards prevents noisy latency spikes from corrupting optimization loops.",
        ["benchmark", "latency", "optimization"],
    ),
]

# Queries include exact identifiers, morphological/typo variants, and semantic phrases.
EVAL_QUERIES: list[tuple[str, str]] = [
    ("4-bit nibble packing attention sink FP16", "MEM-KV-01"),
    ("quantizaton nibbels atention snk", "MEM-KV-01"),
    ("concurrent readers single writer WAL", "MEM-SQL-02"),
    ("write-ahead logging checkpoint commits", "MEM-SQL-02"),
    ("merge BM25 lexical rankings cosine similarity", "MEM-RRF-03"),
    ("reciprocral rank fushion lexical", "MEM-RRF-03"),
    ("co-activated memories exponential decay edges", "MEM-HEB-04"),
    ("newline-delimited JSON-RPC 2.0 stdio transport", "MEM-MCP-05"),
    ("SHA-256 hashed episodic shard serializer", "MEM-SHARD-06"),
    ("randomized election timeouts append-only logs", "MEM-RAFT-07"),
    ("linear memory bounds deterministic fuel metering", "MEM-WASM-08"),
    ("W3C traceparent headers microservice spans", "MEM-OBS-09"),
    ("exit-0 shell command sealed release receipts", "MEM-CI-10"),
    ("shortest multi-hop paths bounded k-hop subgraphs", "MEM-GRAPH-11"),
    ("three-run median latency regression guard", "MEM-PERF-12"),
]


def _score_rankings(ranked_lists: list[tuple[list[str], str]]) -> dict[str, float]:
    recall1 = 0
    recall3 = 0
    mrr_sum = 0.0
    total = len(ranked_lists)
    for ids, expected in ranked_lists:
        if expected in ids[:1]:
            recall1 += 1
        if expected in ids[:3]:
            recall3 += 1
        if expected in ids:
            mrr_sum += 1.0 / (ids.index(expected) + 1)
    return {
        "recall_at_1": round(recall1 / total, 4),
        "recall_at_3": round(recall3 / total, 4),
        "mrr": round(mrr_sum / total, 4),
    }


def run_benchmark(dimensions: int = 128, rounds: int = 5) -> dict[str, Any]:
    store = VectorStore(db_path=":memory:", dimensions=dimensions, use_ane=False)
    for item_id, content, tags in CORPUS:
        store.put(item_id, content, tags=tags)

    hebbian = HebbianNetwork()
    hebbian.fire("MEM-KV-01", "MEM-PERF-12", delta=0.6)
    hebbian.fire("MEM-RRF-03", "MEM-HEB-04", delta=0.5)
    hebbian.fire("MEM-MCP-05", "MEM-SHARD-06", delta=0.5)
    associative = AssociativeRecallEngine(store, hebbian)

    semantic_runs: list[tuple[list[str], str]] = []
    bm25_runs: list[tuple[list[str], str]] = []
    hybrid_runs: list[tuple[list[str], str]] = []
    assoc_runs: list[tuple[list[str], str]] = []

    latencies_us: dict[str, list[float]] = {
        "semantic_only": [],
        "bm25_only": [],
        "hybrid_rrf": [],
        "associative_recall": [],
    }

    for r in range(rounds):
        for query, expected in EVAL_QUERIES:
            t0 = time.perf_counter()
            sem = store.search_semantic(query, top_k=5)
            latencies_us["semantic_only"].append((time.perf_counter() - t0) * 1e6)

            t0 = time.perf_counter()
            bm = store.bm25.score(query)[:5]
            latencies_us["bm25_only"].append((time.perf_counter() - t0) * 1e6)

            t0 = time.perf_counter()
            hyb = store.search_hybrid(query, top_k=5)
            latencies_us["hybrid_rrf"].append((time.perf_counter() - t0) * 1e6)

            t0 = time.perf_counter()
            assoc = associative.recall(query, top_k=5, expand_synaptic=True)
            latencies_us["associative_recall"].append((time.perf_counter() - t0) * 1e6)

            if r == 0:
                semantic_runs.append(([item.item_id for item, _ in sem], expected))
                bm25_runs.append(([doc_id for doc_id, _ in bm], expected))
                hybrid_runs.append(([hit["item_id"] for hit in hyb], expected))
                assoc_runs.append(([hit["item_id"] for hit in assoc], expected))

    results = {
        "corpus_size": len(CORPUS),
        "query_count": len(EVAL_QUERIES),
        "dimensions": dimensions,
        "rounds": rounds,
        "modes": {
            "semantic_only": {
                **_score_rankings(semantic_runs),
                "median_latency_us": round(statistics.median(latencies_us["semantic_only"]), 1),
            },
            "bm25_only": {
                **_score_rankings(bm25_runs),
                "median_latency_us": round(statistics.median(latencies_us["bm25_only"]), 1),
            },
            "hybrid_rrf": {
                **_score_rankings(hybrid_runs),
                "median_latency_us": round(statistics.median(latencies_us["hybrid_rrf"]), 1),
            },
            "associative_recall": {
                **_score_rankings(assoc_runs),
                "median_latency_us": round(statistics.median(latencies_us["associative_recall"]), 1),
            },
        },
    }
    store.close()
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="APEX Memory SDK hybrid retrieval benchmark")
    parser.add_argument("--dimensions", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    report = run_benchmark(dimensions=args.dimensions, rounds=args.rounds)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(
        f"APEX Memory Retrieval Benchmark "
        f"(corpus={report['corpus_size']}, queries={report['query_count']}, dim={report['dimensions']})"
    )
    print(f"{'Mode':<22} {'R@1':>8} {'R@3':>8} {'MRR':>8} {'Median us':>12}")
    print("-" * 62)
    for mode, stats in report["modes"].items():
        print(
            f"{mode:<22} {stats['recall_at_1']:>8.4f} {stats['recall_at_3']:>8.4f} "
            f"{stats['mrr']:>8.4f} {stats['median_latency_us']:>12.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
