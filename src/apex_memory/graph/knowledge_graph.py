from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path
from typing import Any

from apex_memory.exceptions import NodeNotFoundError


class Entity:
    def __init__(
        self,
        entity_id: str,
        label: str,
        properties: dict[str, Any] | None = None,
        created_at: str | None = None,
    ) -> None:
        self.entity_id = entity_id
        self.label = label
        self.properties = properties or {}
        self.created_at = created_at or dt.datetime.now(dt.timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "label": self.label,
            "properties": self.properties,
            "created_at": self.created_at,
        }


class Relation:
    def __init__(
        self,
        source_id: str,
        relation: str,
        target_id: str,
        properties: dict[str, Any] | None = None,
        created_at: str | None = None,
    ) -> None:
        self.source_id = source_id
        self.relation = relation
        self.target_id = target_id
        self.properties = properties or {}
        self.created_at = created_at or dt.datetime.now(dt.timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "relation": self.relation,
            "target_id": self.target_id,
            "properties": self.properties,
            "created_at": self.created_at,
        }


class KnowledgeGraph:
    def __init__(self, db_path: Path | str | None = None) -> None:
        self.entities: dict[str, Entity] = {}
        self.relations: list[Relation] = []
        self._outgoing: dict[str, list[Relation]] = {}
        self._incoming: dict[str, list[Relation]] = {}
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
            CREATE TABLE IF NOT EXISTS kg_entities (
                entity_id TEXT PRIMARY KEY,
                label TEXT NOT NULL,
                properties TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS kg_relations (
                source_id TEXT NOT NULL,
                relation TEXT NOT NULL,
                target_id TEXT NOT NULL,
                properties TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (source_id, relation, target_id)
            )
            """
        )
        self._conn.commit()

    def _load_from_db(self) -> None:
        assert self._conn is not None
        cur = self._conn.cursor()
        for eid, label, props_raw, created_at in cur.execute(
            "SELECT entity_id, label, properties, created_at FROM kg_entities"
        ):
            ent = Entity(eid, label, json.loads(props_raw), created_at=created_at)
            self.entities[eid] = ent
            self._outgoing.setdefault(eid, [])
            self._incoming.setdefault(eid, [])
        for src, rel_name, dst, props_raw, created_at in cur.execute(
            "SELECT source_id, relation, target_id, properties, created_at FROM kg_relations"
        ):
            if src in self.entities and dst in self.entities:
                rel = Relation(src, rel_name, dst, json.loads(props_raw), created_at=created_at)
                self.relations.append(rel)
                self._outgoing.setdefault(src, []).append(rel)
                self._incoming.setdefault(dst, []).append(rel)

    def add_entity(
        self, entity_id: str, label: str, properties: dict[str, Any] | None = None
    ) -> Entity:
        ent = Entity(entity_id=entity_id, label=label, properties=properties)
        self.entities[entity_id] = ent
        self._outgoing.setdefault(entity_id, [])
        self._incoming.setdefault(entity_id, [])
        if self._conn is not None:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO kg_entities (entity_id, label, properties, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (ent.entity_id, ent.label, json.dumps(ent.properties), ent.created_at),
            )
            self._conn.commit()
        return ent

    def add_relation(
        self,
        source_id: str,
        relation: str,
        target_id: str,
        properties: dict[str, Any] | None = None,
    ) -> Relation:
        if source_id not in self.entities:
            raise NodeNotFoundError(f"Source entity '{source_id}' does not exist in graph.")
        if target_id not in self.entities:
            raise NodeNotFoundError(f"Target entity '{target_id}' does not exist in graph.")
        rel = Relation(
            source_id=source_id, relation=relation, target_id=target_id, properties=properties
        )
        key = (source_id, relation, target_id)
        self.relations = [
            r for r in self.relations if (r.source_id, r.relation, r.target_id) != key
        ]
        self.relations.append(rel)
        out_list = [
            r for r in self._outgoing.get(source_id, []) if (r.source_id, r.relation, r.target_id) != key
        ]
        out_list.append(rel)
        self._outgoing[source_id] = out_list
        in_list = [
            r for r in self._incoming.get(target_id, []) if (r.source_id, r.relation, r.target_id) != key
        ]
        in_list.append(rel)
        self._incoming[target_id] = in_list
        if self._conn is not None:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO kg_relations
                (source_id, relation, target_id, properties, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    rel.source_id,
                    rel.relation,
                    rel.target_id,
                    json.dumps(rel.properties),
                    rel.created_at,
                ),
            )
            self._conn.commit()
        return rel

    def get_entity(self, entity_id: str) -> Entity | None:
        return self.entities.get(entity_id)

    def get_all_entities(self) -> list[Entity]:
        return list(self.entities.values())

    def get_outgoing(self, source_id: str) -> list[Relation]:
        return list(self._outgoing.get(source_id, ()))

    def get_incoming(self, target_id: str) -> list[Relation]:
        return list(self._incoming.get(target_id, ()))

    def query(
        self, subject: str | None = None, predicate: str | None = None, obj: str | None = None
    ) -> list[Relation]:
        if subject is not None:
            results = self.get_outgoing(subject)
        elif obj is not None:
            results = self.get_incoming(obj)
        else:
            results = list(self.relations)
        if subject is not None:
            results = [r for r in results if r.source_id == subject]
        if predicate is not None:
            pred_l = predicate.lower()
            results = [r for r in results if r.relation.lower() == pred_l]
        if obj is not None:
            results = [r for r in results if r.target_id == obj]
        return results

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_count": len(self.entities),
            "relation_count": len(self.relations),
            "entities": [e.to_dict() for e in self.entities.values()],
            "relations": [r.to_dict() for r in self.relations],
        }
