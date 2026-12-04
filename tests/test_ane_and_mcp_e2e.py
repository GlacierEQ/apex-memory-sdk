from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from apex_memory.federation.consolidator import MemoryConsolidator
from apex_memory.graph.knowledge_graph import KnowledgeGraph
from apex_memory.graph.traversal import GraphTraversal
from apex_memory.substrate.ane_embeddings import ANEEmbeddingEngine
from apex_memory.substrate.vector_store import VectorStore
from apex_memory.synapse.hebbian import HebbianNetwork


def test_ane_embedding_engine_imports_caches_and_embeds():
    ANEEmbeddingEngine._model_cache.clear()
    engine_a = ANEEmbeddingEngine(dimensions=64, max_seq_len=32)
    engine_b = ANEEmbeddingEngine(dimensions=64, max_seq_len=32)

    status = engine_a.status()
    assert status["dimensions"] == 64
    assert status["max_seq_len"] == 32
    assert status["backend"] in {"ANE (CoreML)", "PyTorch CPU", "hash fallback"}

    vec_a = engine_a.embed("hybrid vector retrieval over sqlite")
    vec_b = engine_b.embed("hybrid vector retrieval over sqlite")
    vec_other = engine_a.embed("strawberry cheesecake frosting recipe")

    assert len(vec_a) == 64
    assert vec_a == vec_b
    assert ANEEmbeddingEngine.cosine_similarity(vec_a, vec_b) > 0.99
    assert ANEEmbeddingEngine.cosine_similarity(vec_a, vec_other) < 0.99

    batch = engine_a.embed_batch(["alpha", "beta"])
    assert len(batch) == 2
    assert all(len(v) == 64 for v in batch)


def test_readme_api_contract_executes_cleanly():
    store = VectorStore(":memory:", dimensions=64)
    store.put(
        item_id="DOC-001",
        content="Hybrid KV cache keeps attention sink tokens in FP16 and cold tokens in INT4",
        tags=["inference", "quantization"],
    )
    store.put(
        item_id="DOC-002",
        content="SQLite WAL mode allows concurrent readers during background shard consolidation",
        tags=["storage", "sqlite"],
    )

    results = store.search_hybrid("attention sink quantization", top_k=2)
    assert len(results) >= 1
    assert results[0]["item_id"] == "DOC-001"
    assert results[0]["rrf_score"] > 0

    network = HebbianNetwork()
    network.fire("KV_QUANTIZATION", "ATTENTION_SINK", delta=0.4)
    edge2 = network.fire("KV_QUANTIZATION", "ATTENTION_SINK", delta=0.3)
    assert round(edge2.weight, 2) == 0.70
    network.apply_decay(factor=0.9)
    associated = network.get_associations("KV_QUANTIZATION", min_weight=0.5)
    assert len(associated) == 1
    assert associated[0]["node"] == "ATTENTION_SINK"

    kg = KnowledgeGraph()
    kg.add_entity("AGENT_ROUTER", "Agent", {"tier": "primary"})
    kg.add_entity("MEMORY_STORE", "Service", {"backend": "sqlite"})
    kg.add_entity("SHARD_01", "Artifact", {"verified": True})
    kg.add_relation("AGENT_ROUTER", "QUERIES", "MEMORY_STORE")
    kg.add_relation("MEMORY_STORE", "EXPORTS", "SHARD_01")
    path = GraphTraversal.shortest_path(kg, "AGENT_ROUTER", "SHARD_01")
    assert path == ["AGENT_ROUTER", "MEMORY_STORE", "SHARD_01"]

    consolidator = MemoryConsolidator(store, network, kg)
    shard = consolidator.consolidate("SHARD-2026-12-04")
    assert shard["shard_id"] == "SHARD-2026-12-04"
    assert shard["memory_count"] == 2
    assert len(shard["shard_hash"]) == 64
    store.close()


def test_mcp_stdio_subprocess_end_to_end():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = str(Path(tmpdir) / "mcp_e2e.sqlite3")
        env = dict(os.environ)
        env["APEX_MEMORY_DB"] = db_path
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "memory_remember",
                    "arguments": {
                        "item_id": "RPC-1",
                        "content": "Zero-dependency local MCP memory server",
                        "tags": ["mcp", "local"],
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "memory_recall",
                    "arguments": {"query": "local MCP memory", "top_k": 2},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "memory_associate",
                    "arguments": {"node_a": "RPC-1", "node_b": "RPC-2", "delta": 0.4},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "memory_graph_add",
                    "arguments": {
                        "source": "ClientAgent",
                        "relation": "CALLS",
                        "target": "MemoryMCP",
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "memory_graph_query",
                    "arguments": {"subject": "ClientAgent"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "memory_consolidate",
                    "arguments": {"shard_id": "SHARD-MCP-E2E"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {"name": "memory_health", "arguments": {}},
            },
        ]

        stdin_payload = "\n".join(json.dumps(req) for req in requests) + "\n{malformed-json\n"
        proc = subprocess.run(
            [sys.executable, "-m", "apex_memory.cli.main", "mcp"],
            input=stdin_payload,
            capture_output=True,
            text=True,
            env=env,
            timeout=20,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        lines = [line for line in proc.stdout.strip().splitlines() if line.strip()]
        assert len(lines) == len(requests) + 1

        responses = [json.loads(line) for line in lines]
        assert responses[0]["result"]["serverInfo"]["name"] == "apex-memory"
        tool_names = {t["name"] for t in responses[1]["result"]["tools"]}
        assert {
            "memory_remember",
            "memory_recall",
            "memory_associate",
            "memory_graph_add",
            "memory_graph_query",
            "memory_consolidate",
            "memory_health",
        }.issubset(tool_names)

        for idx in range(2, 9):
            assert responses[idx]["result"]["isError"] is False

        health_payload = json.loads(responses[8]["result"]["content"][0]["text"])
        assert health_payload["memory_count"] == 1
        assert health_payload["synapse_count"] == 1
        assert health_payload["graph_entity_count"] == 2
        assert responses[-1]["error"]["code"] == -32700
