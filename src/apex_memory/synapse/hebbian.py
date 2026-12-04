from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path
from typing import Any


class SynapticEdge:
    def __init__(
        self,
        source: str,
        target: str,
        weight: float = 0.1,
        co_activations: int = 1,
        last_activated: str | None = None,
    ) -> None:
        self.source = source
        self.target = target
        self.weight = min(max(weight, 0.0), 1.0)
        self.co_activations = co_activations
        self.last_activated = last_activated or dt.datetime.now(dt.timezone.utc).isoformat()

    def reinforce(self, delta: float = 0.15) -> None:
        self.weight = min(self.weight + delta, 1.0)
        self.co_activations += 1
        self.last_activated = dt.datetime.now(dt.timezone.utc).isoformat()

    def decay(self, factor: float = 0.98) -> None:
        self.weight = max(self.weight * factor, 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "weight": round(self.weight, 4),
            "co_activations": self.co_activations,
            "last_activated": self.last_activated,
        }


class HebbianNetwork:
    def __init__(self, db_path: Path | str | None = None) -> None:
        self.edges: dict[tuple[str, str], SynapticEdge] = {}
        self._conn: sqlite3.Connection | None = None
        if db_path is not None:
            path_str = str(db_path)
            self._conn = sqlite3.connect(path_str)
            self._init_db(path_str != ":memory:")
            self._load_from_db()

    def _init_db(self, enable_wal: bool) -> None:
        assert self._conn is not None
        cur = self._conn.cursor()
        if enable_wal:
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA busy_timeout=5000")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS hebbian_edges (
                source TEXT NOT NULL,
                target TEXT NOT NULL,
                weight REAL NOT NULL,
                co_activations INTEGER NOT NULL,
                last_activated TEXT NOT NULL,
                PRIMARY KEY (source, target)
            )
            """
        )
        self._conn.commit()

    def _load_from_db(self) -> None:
        assert self._conn is not None
        for src, dst, weight, co_act, last_act in self._conn.execute(
            "SELECT source, target, weight, co_activations, last_activated FROM hebbian_edges"
        ):
            k = self._key(src, dst)
            self.edges[k] = SynapticEdge(
                source=k[0],
                target=k[1],
                weight=float(weight),
                co_activations=int(co_act),
                last_activated=str(last_act),
            )

    def _persist_edge(self, edge: SynapticEdge) -> None:
        if self._conn is None:
            return
        self._conn.execute(
            """
            INSERT OR REPLACE INTO hebbian_edges
            (source, target, weight, co_activations, last_activated)
            VALUES (?, ?, ?, ?, ?)
            """,
            (edge.source, edge.target, edge.weight, edge.co_activations, edge.last_activated),
        )
        self._conn.commit()

    def _key(self, a: str, b: str) -> tuple[str, str]:
        return (a, b) if a <= b else (b, a)

    def fire(self, node_a: str, node_b: str, delta: float = 0.15) -> SynapticEdge:
        if node_a == node_b:
            raise ValueError("Cannot connect node to itself in Hebbian pair.")
        k = self._key(node_a, node_b)
        if k in self.edges:
            edge = self.edges[k]
            edge.reinforce(delta)
        else:
            edge = SynapticEdge(source=k[0], target=k[1], weight=delta, co_activations=1)
            self.edges[k] = edge
        self._persist_edge(edge)
        return edge

    def fire_cluster(self, nodes: list[str], delta: float = 0.1) -> None:
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                self.fire(nodes[i], nodes[j], delta=delta)

    def apply_decay(self, factor: float = 0.95) -> None:
        to_prune: list[tuple[str, str]] = []
        for k, edge in self.edges.items():
            edge.decay(factor)
            if edge.weight < 0.01:
                to_prune.append(k)
            else:
                self._persist_edge(edge)
        for k in to_prune:
            del self.edges[k]
            if self._conn is not None:
                self._conn.execute(
                    "DELETE FROM hebbian_edges WHERE source = ? AND target = ?",
                    (k[0], k[1]),
                )
        if to_prune and self._conn is not None:
            self._conn.commit()

    def get_associations(self, node: str, min_weight: float = 0.05) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for (a, b), edge in self.edges.items():
            if edge.weight < min_weight:
                continue
            if a == node:
                results.append(
                    {"node": b, "weight": edge.weight, "co_activations": edge.co_activations}
                )
            elif b == node:
                results.append(
                    {"node": a, "weight": edge.weight, "co_activations": edge.co_activations}
                )
        results.sort(key=lambda x: float(x["weight"]), reverse=True)
        return results

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_count": len(self.edges),
            "edges": [e.to_dict() for e in self.edges.values()],
        }
