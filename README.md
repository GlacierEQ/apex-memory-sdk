# APEX Memory SDK

[![CI](https://github.com/GlacierEQ/apex-memory-sdk/actions/workflows/ci.yml/badge.svg)](https://github.com/GlacierEQ/apex-memory-sdk/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/apex-memory-sdk.svg)](https://pypi.org/project/apex-memory-sdk/)
[![Downloads](https://img.shields.io/pypi/dm/apex-memory-sdk.svg)](https://pypi.org/project/apex-memory-sdk/)
[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Zero Dependency](https://img.shields.io/badge/dependencies-pure%20python%20%2B%20sqlite3-brightgreen.svg)](https://docs.python.org/3/library/sqlite3.html)
[![Protocol](https://img.shields.io/badge/MCP-JSON--RPC%202.0-purple.svg)](https://modelcontextprotocol.io/)

**APEX Memory SDK** is a sovereign omniversal semantic memory engine and knowledge graph mesh designed for autonomous agent fleets. It combines zero-dependency local SQLite vector storage, subword n-gram vector embeddings (with optional Apple Neural Engine acceleration), BM25 hybrid lexical ranking, Reciprocal Rank Fusion, dynamic Hebbian synaptic reinforcement, persistent directed knowledge graphs, and cryptographic episodic shard consolidation.

```mermaid
flowchart TD
    AgentFleet["Autonomous Agent Fleet (Claude Code / Antigravity / OpenCode)"]
    subgraph Engine["APEX Omniversal Memory Engine"]
        API["CLI & MCP JSON-RPC 2.0 Server"]
        subgraph Substrate["Storage & Search Substrate"]
            VStore["SQLite Vector Store<br/>(Subword n-gram / ANE + Cosine)"]
            BM25["BM25 Lexical Indexer<br/>(Term Frequency & IDF)"]
            RRF["Reciprocal Rank Fusion<br/>(Hybrid Search)"]
        end
        subgraph Neural["Synaptic & Relational Graph"]
            Hebbian["Hebbian Synapse Network<br/>('Cells that fire together wire together')"]
            KGraph["Directed Knowledge Graph<br/>(Typed Entities & Transitive Paths)"]
        end
        Consolidator["Episodic Shard Consolidator<br/>(SHA-256 Portable Shards)"]
    end

    AgentFleet --> API
    API --> RRF
    API --> Hebbian
    API --> KGraph
    RRF --> VStore
    RRF --> BM25
    Consolidator --> VStore
    Consolidator --> Hebbian
```

---

## Key Capabilities

1. **Zero-Dependency Vector Storage**: Pure Python and native SQLite3 vector storage without heavyweight external C-extensions or external vector databases.
2. **Subword N-Gram & Optional ANE Embeddings**: Deterministic offline character n-gram vectorization with typo tolerance, plus optional Apple Neural Engine (CoreML) acceleration via `ANEEmbeddingEngine` with automatic graceful fallback.
3. **BM25 & Reciprocal Rank Fusion (RRF)**: Combines dense vector cosine similarity with exact lexical term frequency scoring for hybrid recall precision.
4. **Hebbian Synaptic Network**: Implements biological Hebbian reinforcement ("cells that fire together wire together") with exponential temporal decay and automatic weak-link pruning.
5. **Directed Knowledge Graph**: Typed entities and labeled relations supporting shortest-path search, k-hop subgraph extraction, and structured relation queries.
6. **Cryptographic Episodic Shard Consolidation**: Serializes memories, synaptic edges, and knowledge graph triples into SHA-256-hashed portable JSON shards.
7. **Model Context Protocol (MCP) Server**: Exposes 7 persistent memory tools over standard stdio JSON-RPC 2.0 (plus local HTTP daemon mode).

---

## Installation

```bash
pip install apex-memory-sdk
```

Or install from a local clone for development:

```bash
git clone https://github.com/GlacierEQ/apex-memory-sdk.git
cd apex-memory-sdk
pip install -e ".[test]"
```

Verify installation:

```bash
apex-memory info
```

---

## Python API Usage

Every snippet below is covered by automated regression tests in `tests/test_ane_and_mcp_e2e.py`.

### 1. Vector Store & Hybrid Search

```python
from apex_memory.substrate.vector_store import VectorStore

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
for hit in results:
    print(f"[{hit['item_id']}] RRF={hit['rrf_score']:.4f} -> {hit['content']}")
```

### 2. Hebbian Synapse Reinforcement

```python
from apex_memory.synapse.hebbian import HebbianNetwork

network = HebbianNetwork()

# Co-activation strengthens synaptic connection weight
network.fire("KV_QUANTIZATION", "ATTENTION_SINK", delta=0.4)
edge = network.fire("KV_QUANTIZATION", "ATTENTION_SINK", delta=0.3)
print(f"Synaptic weight: {edge.weight:.2f}")  # 0.70

# Simulate temporal decay over inactive synapses
network.apply_decay(factor=0.9)

# Associative activation recall
associated = network.get_associations("KV_QUANTIZATION", min_weight=0.5)
print("Strongly associated nodes:", associated)
```

### 3. Directed Knowledge Graph Traversals

```python
from apex_memory.graph.knowledge_graph import KnowledgeGraph
from apex_memory.graph.traversal import GraphTraversal

kg = KnowledgeGraph()
kg.add_entity("AGENT_ROUTER", "Agent", {"tier": "primary"})
kg.add_entity("MEMORY_STORE", "Service", {"backend": "sqlite"})
kg.add_entity("SHARD_01", "Artifact", {"verified": True})

kg.add_relation("AGENT_ROUTER", "QUERIES", "MEMORY_STORE")
kg.add_relation("MEMORY_STORE", "EXPORTS", "SHARD_01")

path = GraphTraversal.shortest_path(kg, "AGENT_ROUTER", "SHARD_01")
print("Shortest path:", " -> ".join(path))
```

### 4. Episodic Memory Shard Consolidation

```python
from apex_memory.federation.consolidator import MemoryConsolidator

consolidator = MemoryConsolidator(store, network, kg)
shard = consolidator.consolidate("SHARD-2026-12-04")

print("Consolidated Shard ID:", shard["shard_id"])
print("Memories:", shard["memory_count"])
print("SHA-256 Digest:", shard["shard_hash"])
```

---

## CLI Reference

```bash
# Check memory status and substrate health
apex-memory info

# Store a memory item with metadata tags
apex-memory remember "ARCH-01" "Use Reciprocal Rank Fusion for hybrid lexical + vector recall" --tags architecture retrieval

# Recall memories using hybrid vector + BM25 search
apex-memory recall "hybrid lexical vector recall" --top-k 3

# Reinforce synaptic association between two conceptual nodes
apex-memory associate "RRF_Fusion" "Hybrid_Search" --delta 0.5

# Consolidate memory shard to file
apex-memory consolidate "SHARD-001" -o "/tmp/shard_001.json"

# Launch MCP stdio JSON-RPC 2.0 server
apex-memory mcp
```

---

## Model Context Protocol (MCP) Integration

Add `apex-memory` to any MCP-compatible client configuration:

```json
{
  "mcpServers": {
    "apex-memory": {
      "command": "apex-memory",
      "args": ["mcp"],
      "env": {
        "APEX_MEMORY_DB": "~/.apex/memory.sqlite3"
      }
    }
  }
}
```

Exposed MCP Tools:
- `memory_remember`: Store arbitrary text payload with tags, metadata, and synaptic links.
- `memory_recall`: Retrieve top-k relevant memories via hybrid search + optional Hebbian expansion.
- `memory_associate`: Dynamically reinforce synaptic connections.
- `memory_graph_add`: Register knowledge graph entities and directed relations.
- `memory_graph_query`: Query relations by subject, predicate, or object.
- `memory_consolidate`: Package episodic memories, synapses, and graph into a SHA-256 hashed shard.
- `memory_health`: Return store health, memory count, synapse count, and graph entity count.

---

## Retrieval Benchmark & Testing

Run the deterministic hybrid retrieval benchmark (Recall@1, Recall@3, MRR, and median query latency):

```bash
PYTHONPATH=src python3 benchmarks/retrieval_bench.py
```

Run the full offline test suite:

```bash
PYTHONPATH=src pytest -v
```
