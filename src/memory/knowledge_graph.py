"""
Persistent Entity-Relationship Knowledge Graph Engine for EverOS Memory Engine.
Stores and queries directional semantic triples (Subject -[RELATION]-> Object)
enabling multi-hop relational reasoning across factions, cities, characters, and departments.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Set, Tuple


class KnowledgeGraph:
    """
    Directional Knowledge Graph with JSON persistence and multi-hop graph traversal.
    """

    def __init__(self, graph_path: Optional[Path] = None, seed_baseline: bool = True):
        self.graph_path = graph_path or Path("./memories/graph/knowledge_graph.json")
        self.graph_path.parent.mkdir(parents=True, exist_ok=True)
        self.seed_baseline = seed_baseline
        self.entities: Dict[str, Dict[str, Any]] = {}
        self.triples: List[Dict[str, Any]] = []
        self._adj_out: Dict[str, List[Dict[str, Any]]] = {}
        self._adj_in: Dict[str, List[Dict[str, Any]]] = {}
        self.load()

    def add_entity(self, name: str, entity_type: str = "concept", aliases: Optional[List[str]] = None, metadata: Optional[Dict[str, Any]] = None):
        """Register or update an entity node in the graph."""
        clean_name = name.strip()
        if not clean_name:
            return
        if clean_name not in self.entities:
            self.entities[clean_name] = {
                "name": clean_name,
                "type": entity_type,
                "aliases": aliases or [],
                "metadata": metadata or {},
            }
        else:
            if entity_type != "concept":
                self.entities[clean_name]["type"] = entity_type
            if aliases:
                existing = set(self.entities[clean_name].get("aliases", []))
                existing.update(aliases)
                self.entities[clean_name]["aliases"] = list(existing)

    def add_triple(self, subject: str, relation: str, obj: str, source: str = "dialogue", confidence: float = 1.0) -> bool:
        """
        Add a directional relationship triple: (Subject) -[RELATION]-> (Object).
        Returns True if newly added, False if already present.
        """
        sub = subject.strip()
        rel = relation.strip().upper().replace(" ", "_")
        target = obj.strip()

        if not sub or not rel or not target:
            return False

        # Ensure entities are registered
        self.add_entity(sub)
        self.add_entity(target)

        # Deduplicate
        for t in self.triples:
            if (
                t["subject"].lower() == sub.lower()
                and t["relation"].lower() == rel.lower()
                and t["object"].lower() == target.lower()
            ):
                return False

        triple_data = {
            "subject": sub,
            "relation": rel,
            "object": target,
            "source": source,
            "confidence": confidence,
        }
        self.triples.append(triple_data)
        self._rebuild_adjacency()
        self.save()
        return True

    def _rebuild_adjacency(self):
        """Rebuild outgoing and incoming adjacency lookup maps."""
        self._adj_out = {}
        self._adj_in = {}
        for t in self.triples:
            sub = t["subject"].lower()
            obj = t["object"].lower()
            if sub not in self._adj_out:
                self._adj_out[sub] = []
            self._adj_out[sub].append(t)

            if obj not in self._adj_in:
                self._adj_in[obj] = []
            self._adj_in[obj].append(t)

    def find_entity_node(self, query: str) -> Optional[str]:
        """Find the exact canonical entity key matching a name or alias."""
        clean = query.strip().lower()
        if not clean:
            return None

        # Direct match
        for name in self.entities:
            if name.lower() == clean:
                return name

        # Alias match
        for name, data in self.entities.items():
            for alias in data.get("aliases", []):
                if alias.lower() == clean:
                    return name

        # Partial substring match
        for name in self.entities:
            if clean in name.lower() or name.lower() in clean:
                return name
        return None

    def query_relationships(self, entity_name: str, max_depth: int = 2) -> List[Dict[str, Any]]:
        """
        Traverse graph outward and inward from an entity to find all connected knowledge up to max_depth hops.
        """
        canonical = self.find_entity_node(entity_name)
        if not canonical:
            return []

        visited: Set[str] = {canonical.lower()}
        results: List[Dict[str, Any]] = []
        queue: List[Tuple[str, int]] = [(canonical.lower(), 1)]

        while queue:
            curr_entity, depth = queue.pop(0)
            if depth > max_depth:
                continue

            # Outgoing relations: (curr_entity) -[REL]-> (Other)
            for t in self._adj_out.get(curr_entity, []):
                results.append({**t, "hop_depth": depth, "direction": "outgoing"})
                target = t["object"].lower()
                if target not in visited and depth < max_depth:
                    visited.add(target)
                    queue.append((target, depth + 1))

            # Incoming relations: (Other) -[REL]-> (curr_entity)
            for t in self._adj_in.get(curr_entity, []):
                results.append({**t, "hop_depth": depth, "direction": "incoming"})
                source = t["subject"].lower()
                if source not in visited and depth < max_depth:
                    visited.add(source)
                    queue.append((source, depth + 1))

        return results

    def format_relations_as_text(self, entity_name: str, max_depth: int = 2) -> str:
        """Format connected graph relations into readable facts for prompt injection."""
        rels = self.query_relationships(entity_name, max_depth=max_depth)
        if not rels:
            return ""

        lines = []
        seen = set()
        for r in rels:
            triple_str = f"({r['subject']}) -[{r['relation']}]-> ({r['object']})"
            if triple_str not in seen:
                seen.add(triple_str)
                lines.append(f"• {triple_str}")
        return "\n".join(lines)

    def query_by_relation(self, relation: str, target_object: Optional[str] = None) -> List[Dict[str, Any]]:
        """Find all triples with a specific relationship type (e.g. MEMBER_OF, LEADER_OF)."""
        rel_clean = relation.strip().upper()
        results = []
        for t in self.triples:
            if t["relation"] == rel_clean:
                if target_object:
                    if target_object.lower() in t["object"].lower():
                        results.append(t)
                else:
                    results.append(t)
        return results

    def save(self):
        """Save graph to JSON and generate markdown summary."""
        data = {
            "entities": self.entities,
            "triples": self.triples,
        }
        self.graph_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        # Save human-readable markdown overview
        overview_path = self.graph_path.parent / "graph_overview.md"
        md_lines = [
            "# EverOS Master Knowledge Graph Overview",
            f"- **Total Entities**: {len(self.entities)}",
            f"- **Total Semantic Triples**: {len(self.triples)}",
            "",
            "## Entity Triples Directory",
        ]
        for t in sorted(self.triples, key=lambda x: (x["relation"], x["subject"])):
            md_lines.append(f"- **{t['subject']}** —`{t['relation']}`→ **{t['object']}** *(source: {t['source']})*")

        overview_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    def load(self):
        """Load graph from JSON file if present."""
        if not self.graph_path.exists():
            if self.seed_baseline:
                self._seed_baseline_graph()
            return

        try:
            data = json.loads(self.graph_path.read_text(encoding="utf-8"))
            self.entities = data.get("entities", {})
            self.triples = data.get("triples", [])
            self._rebuild_adjacency()
        except Exception:
            if self.seed_baseline:
                self._seed_baseline_graph()

    def _seed_baseline_graph(self):
        """Seed foundational factions, locations, and personnel into the knowledge graph."""
        # Core Factions & Locations
        self.add_triple("Guild of the Black Sky", "HEADQUARTERED_IN", "City of Confluence", "baseline_lore")
        self.add_triple("The Grove", "LOCATED_IN", "Haven", "baseline_lore")
        self.add_triple("Kingdom of Eponore", "LOCATED_IN", "Solaria", "baseline_lore")
        self.add_triple("White Ravens", "HEADQUARTERED_IN", "Vetus Mundi", "baseline_lore")

        # Black Sky Roster & Roles
        self.add_triple("Sir Garon Ironrock", "OPERATIONS_CHAIR_OF", "Guild of the Black Sky", "baseline_roster")
        self.add_triple("High Venture Brennen Farno", "TRADE_CHAIR_OF", "Guild of the Black Sky", "baseline_roster")
        self.add_triple("Chairman Toland", "RND_CHAIR_OF", "Guild of the Black Sky", "baseline_roster")
        self.add_triple("Chairman Toland", "DIRECTS", "Corpus Corpus Collegium", "baseline_roster")
        self.add_triple("Corpus Corpus Collegium", "DEPARTMENT_OF", "Guild of the Black Sky", "baseline_roster")
        self.add_triple("Executive Chef Cyfnerth", "HEAD_CHEF_OF", "Guild of the Black Sky", "baseline_roster")
        self.add_triple("Nikos the Benevolent", "HARMONY_OFFICER_OF", "Guild of the Black Sky", "baseline_roster")
        self.add_triple("Lil' Timmy", "LOGISTICS_COORDINATOR_OF", "Guild of the Black Sky", "baseline_roster")
        self.add_triple("Elspeth Ortell", "BATTLE_MAGE_OF", "Guild of the Black Sky", "baseline_roster")
        self.add_triple("Owain Fairwind", "FIRST_AERONAUT_OF", "Guild of the Black Sky", "baseline_roster")
        self.add_triple("Owain Fairwind", "OWNS", "Toast and Melt", "baseline_roster")

        # Grove Roster
        self.add_triple("Dane McKaelish", "MEMBER_OF", "The Grove", "baseline_roster")
        self.add_triple("Dane McKaelish", "RESIDES_IN", "Haven", "baseline_roster")
        self.add_triple("High Priestess Oonagh", "LEADER_OF", "The Grove", "baseline_roster")

        self.save()
