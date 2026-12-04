from __future__ import annotations

import pytest

from apex_memory.exceptions import NodeNotFoundError
from apex_memory.graph.knowledge_graph import KnowledgeGraph
from apex_memory.graph.traversal import GraphTraversal


def test_knowledge_graph_and_traversal():
    graph = KnowledgeGraph()
    graph.add_entity("OrchestratorAgent", "Agent")
    graph.add_entity("MemorySubstrate", "Service")
    graph.add_entity("SQLiteStore", "Storage")
    graph.add_entity("ShardArchive", "Artifact")

    graph.add_relation("OrchestratorAgent", "QUERIES", "MemorySubstrate")
    graph.add_relation("MemorySubstrate", "PERSISTS_TO", "SQLiteStore")
    graph.add_relation("SQLiteStore", "CONSOLIDATES_INTO", "ShardArchive")

    with pytest.raises(NodeNotFoundError):
        graph.add_relation("OrchestratorAgent", "DEPENDS_ON", "NonExistentNode")

    path = GraphTraversal.shortest_path(graph, "OrchestratorAgent", "ShardArchive")
    assert path == ["OrchestratorAgent", "MemorySubstrate", "SQLiteStore", "ShardArchive"]

    subgraph = GraphTraversal.k_hop_subgraph(graph, "OrchestratorAgent", max_hops=1)
    assert len(subgraph["entities"]) == 2
    assert len(subgraph["relations"]) == 1

    queried = graph.query(predicate="PERSISTS_TO")
    assert len(queried) == 1
    assert queried[0].source_id == "MemorySubstrate"
