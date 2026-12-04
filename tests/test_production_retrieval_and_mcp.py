from __future__ import annotations

import math
from pathlib import Path

import pytest

from apex_memory.exceptions import ConsolidationError
from apex_memory.federation.consolidator import MemoryConsolidator
from apex_memory.graph.knowledge_graph import KnowledgeGraph
from apex_memory.graph.traversal import GraphTraversal
from apex_memory.mcp.server import MemoryMCPServer
from apex_memory.substrate.bm25 import BM25Indexer
from apex_memory.substrate.fusion import ReciprocalRankFusion, maximal_marginal_relevance
from apex_memory.substrate.vector_store import VectorStore


def test_bm25_inverted_postings_clean_overwrite_and_bm25_plus() -> None:
    idx = BM25Indexer(k1=1.5, b=0.75, delta=0.5)
    idx.add_document("d1", "quantum thermal hydraulics coolant")
    idx.add_document("d2", "orbital lambert transfer maneuver")
    idx.add_document("d1", "coolant manifold pump")

    assert "quantum" not in idx.doc_freqs
    assert "quantum" not in idx.postings
    assert "d1" in idx.postings["coolant"]

    scores = idx.score("coolant manifold")
    assert scores[0][0] == "d1"
    assert scores[0][1] > 0.0

    assert idx.remove_document("d1") is True
    assert "coolant" not in idx.postings
    assert "coolant" not in idx.doc_freqs


def test_weighted_rrf_and_mmr_diversity_reranking() -> None:
    l1 = [("a", 0.9), ("b", 0.8), ("c", 0.7)]
    l2 = [("c", 5.0), ("d", 4.0), ("a", 1.0)]
    fused = ReciprocalRankFusion.fuse_weighted([l1, l2], weights=[1.0, 2.0], k=60, top_n=3)
    assert fused[0][0] == "c"
    assert len(fused) == 3

    query_vec = [1.0, 1.0]
    candidates = [
        ("dup1", [1.0, 0.05]),
        ("dup2", [1.0, 0.01]),
        ("diverse", [0.05, 1.0]),
    ]
    selected = maximal_marginal_relevance(query_vec, candidates, lambda_param=0.5, top_k=2)
    assert [doc_id for doc_id, _ in selected] == ["dup1", "diverse"]


def test_graph_ppr_weighted_dijkstra_and_cycle_dedup() -> None:
    kg = KnowledgeGraph()
    for node in ("A", "B", "C", "D"):
        kg.add_entity(node, "Concept")
    kg.add_relation("A", "LINKS", "B", {"weight": 1.0})
    kg.add_relation("B", "LINKS", "C", {"weight": 1.0})
    kg.add_relation("A", "SHORTCUT", "C", {"weight": 5.0})
    kg.add_relation("C", "LINKS", "A", {"weight": 1.0})
    kg.add_relation("C", "LINKS", "D", {"weight": 2.0})

    path, cost = GraphTraversal.weighted_shortest_path(kg, "A", "C")
    assert path == ["A", "B", "C"]
    assert cost == pytest.approx(2.0, abs=1e-12)

    sub = GraphTraversal.k_hop_subgraph(kg, "A", max_hops=3)
    rel_keys = [(r["source_id"], r["relation"], r["target_id"]) for r in sub["relations"]]
    assert len(rel_keys) == len(set(rel_keys))

    ppr = GraphTraversal.personalized_pagerank(kg, seeds={"A": 1.0}, alpha=0.85)
    assert sum(ppr.values()) == pytest.approx(1.0, abs=1e-6)
    assert ppr["A"] > ppr["D"]
    assert all(math.isfinite(v) and v >= 0.0 for v in ppr.values())


def test_sqlite_wal_mode_and_shard_tamper_verification(tmp_path: Path) -> None:
    db_file = tmp_path / "mem.sqlite3"
    store = VectorStore(db_path=db_file, use_ane=False)
    mode = store._conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert str(mode).lower() == "wal"

    store.put("m1", "IAPWS-IF97 liquid water enthalpy balance")
    consolidator = MemoryConsolidator(store)
    shard = consolidator.consolidate("s1", "Verified Shard")

    fresh = VectorStore(db_path=":memory:", use_ane=False)
    assert MemoryConsolidator(fresh).load_shard(shard) == 1

    tampered = dict(shard)
    tampered["label"] = "Tampered Label"
    with pytest.raises(ConsolidationError):
        MemoryConsolidator(fresh).load_shard(tampered)

    stripped = {k: v for k, v in shard.items() if k != "shard_hash"}
    with pytest.raises(ConsolidationError):
        MemoryConsolidator(fresh).load_shard(stripped)


def test_nonfinite_inputs_and_duplicate_mmr_candidates_handled() -> None:
    with pytest.raises(ValueError):
        BM25Indexer(k1=float("nan"))
    with pytest.raises(ValueError):
        BM25Indexer(delta=float("inf"))

    kg = KnowledgeGraph()
    kg.add_entity("A", "Concept")
    kg.add_entity("B", "Concept")
    with pytest.raises(ValueError):
        GraphTraversal.personalized_pagerank(kg, seeds={"A": float("inf")})
    with pytest.raises(ValueError):
        GraphTraversal.personalized_pagerank(kg, seeds={"A": 1.0, "B": -1.0})
    with pytest.raises(ValueError):
        GraphTraversal.personalized_pagerank(kg, seeds={"A": 1.0}, tol=float("nan"))

    mmr = maximal_marginal_relevance(
        [1.0, 0.0],
        [("d1", [1.0, 0.0]), ("d1", [0.0, 1.0]), ("d2", [0.5, 0.5])],
        top_k=5,
    )
    assert [doc_id for doc_id, _ in mmr] == ["d1", "d2"]


def test_graph_synapse_and_mcp_persist_across_sqlite_restart(tmp_path: Path) -> None:
    db_file = tmp_path / "unified.sqlite3"
    srv1 = MemoryMCPServer(db_path=str(db_file))
    srv1.dispatch_tool(
        "memory_remember",
        {"item_id": "m1", "content": "persistent graph memory", "related_ids": ["m2"]},
    )
    srv1.dispatch_tool(
        "memory_graph_add",
        {"source": "BM25", "relation": "FUSES_WITH", "target": "PageRank"},
    )

    srv2 = MemoryMCPServer(db_path=str(db_file))
    health = srv2.dispatch_tool("memory_health", {})
    assert health["memory_count"] == 1
    assert health["synapse_count"] == 1
    assert health["graph_entity_count"] == 2
    rels = srv2.dispatch_tool("memory_graph_query", {"subject": "BM25"})
    assert rels["count"] == 1
    assert rels["relations"][0]["target_id"] == "PageRank"

    kg_live = KnowledgeGraph(db_path=db_file)
    kg_live.add_entity("e1", "Node")
    kg_live.add_entity("e2", "Node")
    kg_live.add_relation("e1", "LINKS", "e2", {"w": 1})
    kg_live.add_relation("e1", "LINKS", "e2", {"w": 2})
    assert len(kg_live.query("e1", "LINKS", "e2")) == 1
    assert kg_live.query("e1", "LINKS", "e2")[0].properties == {"w": 2}
    kg_live.close()

    kg_reloaded = KnowledgeGraph(db_path=db_file)
    assert len(kg_reloaded.query("e1", "LINKS", "e2")) == 1
    assert kg_reloaded.query("e1", "LINKS", "e2")[0].properties == {"w": 2}
    kg_reloaded.close()


def test_mcp_stdio_jsonrpc_subprocess_roundtrip(tmp_path: Path) -> None:
    import json
    import os
    import subprocess
    import sys

    db_file = tmp_path / "stdio.sqlite3"
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "memory_remember",
                "arguments": {"item_id": "s1", "content": "piped stdio test"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "memory_health", "arguments": {}},
        },
    ]
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    proc = subprocess.run(
        [sys.executable, "-m", "apex_memory.mcp.server", "--db-path", str(db_file)],
        input="\n".join(json.dumps(r) for r in reqs) + "\n",
        text=True,
        capture_output=True,
        env=env,
        timeout=10,
        check=True,
    )
    lines = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    assert len(lines) == 4
    assert lines[0]["result"]["serverInfo"]["version"] == "1.1.0"
    health_payload = json.loads(lines[3]["result"]["content"][0]["text"])
    assert health_payload["memory_count"] == 1


def test_mcp_health_reports_live_counts_and_graph_entities(tmp_path: Path) -> None:
    db_file = tmp_path / "mcp.sqlite3"
    srv = MemoryMCPServer(db_path=str(db_file))
    srv.dispatch_tool("memory_remember", {"item_id": "m1", "content": "hybrid BM25 vector store"})
    srv.dispatch_tool("memory_graph_add", {"source": "BM25", "relation": "FUSES_WITH", "target": "Vector"})
    health = srv.dispatch_tool("memory_health", {})
    assert health["status"] == "ok"
    assert health["memory_count"] == 1
    assert health["graph_entity_count"] == 2
