from __future__ import annotations

import heapq
import math
from collections import deque
from collections.abc import Mapping
from typing import Any

from apex_memory.graph.knowledge_graph import KnowledgeGraph, Relation


class GraphTraversal:
    @staticmethod
    def shortest_path(graph: KnowledgeGraph, start_id: str, end_id: str) -> list[str] | None:
        if start_id not in graph.entities or end_id not in graph.entities:
            return None
        if start_id == end_id:
            return [start_id]

        queue: deque[list[str]] = deque([[start_id]])
        visited = {start_id}

        while queue:
            path = queue.popleft()
            current = path[-1]

            for rel in graph.get_outgoing(current):
                nxt = rel.target_id
                if nxt == end_id:
                    return path + [nxt]
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(path + [nxt])

        return None

    @staticmethod
    def weighted_shortest_path(
        graph: KnowledgeGraph,
        start_id: str,
        end_id: str,
        weight_key: str = "weight",
    ) -> tuple[list[str], float] | None:
        """Dijkstra non-negative weighted shortest path returning (path, total_cost)."""
        if start_id not in graph.entities or end_id not in graph.entities:
            return None
        if start_id == end_id:
            return [start_id], 0.0

        dist: dict[str, float] = {start_id: 0.0}
        prev: dict[str, str] = {}
        heap: list[tuple[float, str]] = [(0.0, start_id)]

        while heap:
            cost, node = heapq.heappop(heap)
            if cost > dist.get(node, math.inf):
                continue
            if node == end_id:
                path = [end_id]
                while path[-1] != start_id:
                    path.append(prev[path[-1]])
                path.reverse()
                return path, cost

            for rel in graph.get_outgoing(node):
                raw_w = rel.properties.get(weight_key, 1.0)
                w = float(raw_w)
                if not math.isfinite(w) or w < 0.0:
                    raise ValueError("edge weights must be finite and non-negative")
                nxt = rel.target_id
                cand = cost + w
                if cand < dist.get(nxt, math.inf):
                    dist[nxt] = cand
                    prev[nxt] = node
                    heapq.heappush(heap, (cand, nxt))
        return None

    @staticmethod
    def k_hop_subgraph(
        graph: KnowledgeGraph,
        start_id: str,
        max_hops: int = 2,
        bidirectional: bool = False,
    ) -> dict[str, Any]:
        if start_id not in graph.entities:
            return {"entities": [], "relations": []}

        visited_entities = {start_id}
        queue: deque[tuple[str, int]] = deque([(start_id, 0)])
        seen_rel_keys: set[tuple[str, str, str]] = set()
        collected_relations: list[Relation] = []

        while queue:
            curr, depth = queue.popleft()
            if depth >= max_hops:
                continue

            rels = graph.get_outgoing(curr)
            if bidirectional:
                rels = rels + graph.get_incoming(curr)
            for rel in rels:
                key = (rel.source_id, rel.relation, rel.target_id)
                if key not in seen_rel_keys:
                    seen_rel_keys.add(key)
                    collected_relations.append(rel)
                neighbor = rel.target_id if rel.source_id == curr else rel.source_id
                if neighbor not in visited_entities:
                    visited_entities.add(neighbor)
                    queue.append((neighbor, depth + 1))

        return {
            "root": start_id,
            "max_hops": max_hops,
            "entities": [
                graph.entities[eid].to_dict() for eid in sorted(visited_entities) if eid in graph.entities
            ],
            "relations": [r.to_dict() for r in collected_relations],
        }

    @staticmethod
    def personalized_pagerank(
        graph: KnowledgeGraph,
        seeds: Mapping[str, float],
        alpha: float = 0.85,
        tol: float = 1e-9,
        max_iter: int = 200,
    ) -> dict[str, float]:
        """Personalized PageRank over directed graph via power iteration with dangling redistribution."""
        if (
            not math.isfinite(alpha)
            or not 0.0 < alpha < 1.0
            or not math.isfinite(tol)
            or tol <= 0.0
            or max_iter <= 0
        ):
            raise ValueError("finite 0 < alpha < 1, tol > 0, and max_iter > 0 required")
        nodes = list(graph.entities.keys())
        if not nodes:
            return {}

        teleport: dict[str, float] = {n: 0.0 for n in nodes}
        seed_sum = 0.0
        for node_id, weight in seeds.items():
            w_val = float(weight)
            if not math.isfinite(w_val) or w_val < 0.0:
                raise ValueError("seed weights must be finite and non-negative")
            if node_id in teleport and w_val > 0.0:
                teleport[node_id] += w_val
                seed_sum += w_val
        if seed_sum <= 0.0:
            raise ValueError("seeds must contain at least one existing entity with positive weight")
        for n in nodes:
            teleport[n] /= seed_sum

        out_edges: dict[str, list[tuple[str, float]]] = {}
        for n in nodes:
            rels = graph.get_outgoing(n)
            weighted: list[tuple[str, float]] = []
            w_sum = 0.0
            for rel in rels:
                w = float(rel.properties.get("weight", 1.0))
                if not math.isfinite(w) or w < 0.0:
                    raise ValueError("edge weights must be finite and non-negative")
                if w > 0.0:
                    weighted.append((rel.target_id, w))
                    w_sum += w
            out_edges[n] = [(t, w / w_sum) for t, w in weighted] if w_sum > 0.0 else []

        rank = dict(teleport)
        for _ in range(max_iter):
            nxt: dict[str, float] = {n: (1.0 - alpha) * teleport[n] for n in nodes}
            dangling = sum(rank[n] for n in nodes if not out_edges[n])
            if dangling > 0.0:
                for n in nodes:
                    nxt[n] += alpha * dangling * teleport[n]
            for n in nodes:
                rn = rank[n]
                if rn == 0.0:
                    continue
                for target, prob in out_edges[n]:
                    nxt[target] += alpha * rn * prob
            diff = sum(abs(nxt[n] - rank[n]) for n in nodes)
            rank = nxt
            if diff < tol:
                break
        return rank
