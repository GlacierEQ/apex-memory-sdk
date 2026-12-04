from __future__ import annotations

from apex_memory.substrate.bm25 import BM25Indexer
from apex_memory.substrate.embeddings import SubwordEmbeddingEngine
from apex_memory.substrate.vector_store import VectorStore


def test_subword_embedding_engine():
    engine = SubwordEmbeddingEngine(dimensions=64)
    v1 = engine.embed("artificial intelligence autonomous agents")
    v2 = engine.embed("autonomous artificial intelligence systems")
    v3 = engine.embed("completely unrelated baking recipe strawberry pie")

    assert len(v1) == 64
    assert len(v2) == 64

    sim_related = engine.cosine_similarity(v1, v2)
    sim_unrelated = engine.cosine_similarity(v1, v3)
    assert sim_related > sim_unrelated


def test_bm25_indexer():
    indexer = BM25Indexer()
    indexer.add_document("doc1", "distributed consensus raft leader election log replication")
    indexer.add_document("doc2", "kv cache int4 quantization attention sink streaming memory")
    indexer.add_document("doc3", "unrelated garden flowers rose tulip")

    results = indexer.score("quantization attention sink")
    assert len(results) > 0
    top_doc, score = results[0]
    assert top_doc == "doc2"
    assert score > 0.0


def test_vector_store_hybrid_search():
    store = VectorStore(db_path=":memory:", dimensions=64)
    store.put(
        "M1",
        "SQLite WAL mode improves concurrent read latency for local agent stores",
        tags=["storage", "sqlite"],
    )
    store.put(
        "M2",
        "Reciprocal Rank Fusion combines BM25 lexical scores with subword cosine similarity",
        tags=["retrieval", "rrf"],
    )
    store.put(
        "M3",
        "Hebbian synaptic reinforcement strengthens co-activated retrieval clusters",
        tags=["synapse", "memory"],
    )

    item = store.get("M1")
    assert item is not None
    assert item.item_id == "M1"

    hybrid_hits = store.search_hybrid("reciprocal rank fusion lexical similarity", top_k=2)
    assert len(hybrid_hits) >= 1
    assert hybrid_hits[0]["item_id"] == "M2"
