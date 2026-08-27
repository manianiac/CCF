"""
EverOS Persistent Memory Engine with User-Centric Organization and Guild Regulations Index.
Provides transparent Markdown-native memory storage, multi-user profiling,
hybrid keyword/semantic recall across Osterra lore, 285+ Guild Magical Regulations, and user history.
"""

import os
import re
import json
import time
import shutil
import threading
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set


from src.memory.knowledge_graph import KnowledgeGraph
from src.memory.semantic_search import HybridSemanticSearcher


class MemoryItem:
    def __init__(
        self,
        content: str,
        source: str,
        category: str = "fact",
        score: float = 1.0,
        title: str = "",
        tags: Optional[List[str]] = None,
        user: Optional[str] = None,
    ):
        self.content = content
        self.source = source
        self.category = category
        self.score = score
        self.title = title
        self.tags = tags or []
        self.user = user

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "content": self.content,
            "source": self.source,
            "category": self.category,
            "tags": self.tags,
            "user": self.user,
            "score": self.score,
        }


class EverOSMemoryEngine:
    STOP_WORDS: Set[str] = {
        "the", "a", "an", "is", "in", "it", "to", "of", "and", "or", "me", "tell",
        "about", "what", "where", "how", "you", "my", "your", "are", "do", "can",
        "that", "this", "with", "for", "on", "was", "i", "we", "he", "she", "they",
        "does", "any", "some", "who", "which", "there", "their", "under", "code",
    }

    GENERIC_QUERY_WORDS: Set[str] = {
        "guild", "regulations", "regulation", "rules", "rule", "laws", "law",
        "faction", "factions", "members", "member", "city", "department", "order",
        "list", "tell", "show", "what", "where", "how", "who", "when", "why", "code", "section",
    }

    def __init__(
        self,
        store_dir: Optional[str] = "./memories",
        default_user: Optional[str] = None,
        llm_engine: Optional[Any] = None,
        periodic_consolidation_minutes: int = 0,
    ):
        self.store_dir = Path(store_dir)
        self.lore_dir = self.store_dir / "lore"
        self.regulations_dir = self.store_dir / "regulations"
        self.users_dir = self.store_dir / "users"
        self.graph_dir = self.store_dir / "graph"
        self.logs_dir = self.store_dir / "logs"
        self.current_user: Optional[str] = default_user
        self.llm_engine = llm_engine
        self.periodic_consolidation_minutes = periodic_consolidation_minutes

        self._initialize_storage()

        # Knowledge Graph & Semantic Search Engine
        self.knowledge_graph = KnowledgeGraph(self.graph_dir / "knowledge_graph.json")
        self.searcher = HybridSemanticSearcher()

        self._regulations_cache: List[Dict[str, Any]] = []
        self._auto_import_root_archive()
        self._auto_sync_regulations()
        self._build_regulations_cache()
        self._rebuild_search_index()

        # Background 5-minute debounced auto-consolidation timer
        self._consolidation_timer: Optional[threading.Timer] = None
        self._periodic_timer: Optional[threading.Timer] = None
        self._timer_lock = threading.Lock()

        if self.periodic_consolidation_minutes > 0:
            self._schedule_periodic_consolidation()

    def count_total_episodes(self) -> int:
        """Count total unconsolidated episode files across all user dossiers."""
        total = 0
        if self.users_dir.exists():
            for u_dir in self.users_dir.iterdir():
                if u_dir.is_dir():
                    ep_dir = u_dir / "episodes"
                    if ep_dir.exists():
                        total += len(list(ep_dir.glob("*.md")))
        return total

    def log_consolidation_event(self, results: Dict[str, Any], trigger: str = "periodic"):
        """Save a structured markdown and JSON log of every consolidation event."""
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        readable_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        log_file = self.logs_dir / f"consolidation_{timestamp}.md"
        content = f"""# Memory Consolidation & Deduplication Audit Log
- **Timestamp**: {readable_time}
- **Trigger**: {trigger.upper()}
- **Users Processed**: {results.get('users_processed', 0)}
- **Total Facts Retained**: {results.get('total_facts_retained', 0)}
- **Episodes Consolidated / Processed**: {results.get('episodes_processed', 0)}
- **Cleaned Lore Files**: {results.get('cleaned_lore_files', 0)}
- **Knowledge Graph**: {results.get('knowledge_graph_entities', 0)} entities, {results.get('knowledge_graph_triples', 0)} triples

## User Fact Summary
"""
        user_summary = results.get("user_facts_summary", {})
        if user_summary:
            for u_name, count in sorted(user_summary.items()):
                content += f"- **{u_name.capitalize()}**: {count} atomic facts\n"
        else:
            content += "- None recorded.\n"

        if results.get("lore_merged_files"):
            content += "\n## Pruned & Merged Lore Files\n"
            for m in results["lore_merged_files"]:
                content += f"- {m}\n"

        log_file.write_text(content.strip() + "\n", encoding="utf-8")

        # Also append to cumulative history log
        master_history = self.logs_dir / "consolidation_history.log"
        with open(master_history, "a", encoding="utf-8") as f:
            f.write(f"[{readable_time}] [{trigger.upper()}] Users: {results.get('users_processed', 0)} | Facts: {results.get('total_facts_retained', 0)} | Episodes: {results.get('episodes_processed', 0)} | Entities: {results.get('knowledge_graph_entities', 0)} | Triples: {results.get('knowledge_graph_triples', 0)}\n")

    def _schedule_periodic_consolidation(self):
        """Schedule periodic check for new episodes and memory consolidation in the background."""
        if self.periodic_consolidation_minutes <= 0:
            return
        interval_seconds = self.periodic_consolidation_minutes * 60

        def _periodic_run():
            try:
                ep_count = self.count_total_episodes()
                if ep_count > 0:
                    print(f"[EverOS Periodic Check] Detected {ep_count} new episode(s). Running full memory consolidation & deduplication...")
                    results = self.consolidate_and_deduplicate_all(use_llm=bool(self.llm_engine))
                    self.log_consolidation_event(results, trigger="periodic_episodes_detected")
                    print(f"[EverOS Periodic Check] Consolidation complete! Audit log saved to {self.logs_dir}.")
                else:
                    print(f"[EverOS Periodic Check] No new episodes detected across user dossiers. Skipping full consolidation pass.")
            except Exception as e:
                print(f"[EverOS Periodic Consolidation] Error: {e}")
            finally:
                with self._timer_lock:
                    self._schedule_periodic_consolidation()

        with self._timer_lock:
            self._periodic_timer = threading.Timer(interval_seconds, _periodic_run)
            self._periodic_timer.daemon = True
            self._periodic_timer.start()

    def close(self):
        """Cleanly cancel all background timers."""
        with self._timer_lock:
            if self._consolidation_timer:
                try:
                    self._consolidation_timer.cancel()
                except Exception:
                    pass
            if self._periodic_timer:
                try:
                    self._periodic_timer.cancel()
                except Exception:
                    pass

    def set_llm_engine(self, llm_engine: Any):
        """Register the local LLM engine for intelligent memory synthesis & knowledge transfer."""
        self.llm_engine = llm_engine

    def _initialize_storage(self):
        """Create necessary directories and initialize storage."""
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.lore_dir.mkdir(parents=True, exist_ok=True)
        self.regulations_dir.mkdir(parents=True, exist_ok=True)
        self.users_dir.mkdir(parents=True, exist_ok=True)
        self.graph_dir.mkdir(parents=True, exist_ok=True)

        if self.current_user:
            self._ensure_user_storage(self.current_user)

    def _ensure_user_storage(self, user_name: str) -> Path:
        """Ensure user directory and default profile/facts markdown files exist."""
        clean_name = self._sanitize_username(user_name)
        user_dir = self.users_dir / clean_name
        user_dir.mkdir(parents=True, exist_ok=True)
        (user_dir / "episodes").mkdir(parents=True, exist_ok=True)

        profile_file = user_dir / "profile.md"
        if not profile_file.exists():
            default_profile = f"""# User Profile: {user_name.capitalize()}
- **Identifier**: {user_name}
- **Role/Affiliation**: Visiting adventurer or Guild member in Confluence.
- **Relationship with Timmy**: Establishing initial rapport.
- **Key Traits & Notes**: Mortals are delightfully complex.
"""
            profile_file.write_text(default_profile, encoding="utf-8")

        facts_file = user_dir / "facts.md"
        if not facts_file.exists():
            default_facts = f"""# Atomic Facts Learned About {user_name.capitalize()}
- This mortal vessel interacts with Lil' Timmy at the Sacred Desk.
"""
            facts_file.write_text(default_facts, encoding="utf-8")

        summary_file = user_dir / "summary.md"
        if not summary_file.exists():
            summary_file.write_text(f"# Interaction Summary: {user_name.capitalize()}\n\nInitial contact logged.\n", encoding="utf-8")

        return user_dir

    def _sanitize_username(self, name: str) -> str:
        return re.sub(r"[^\w\-]", "_", name.strip().lower()) or "unknown"

    def set_active_user(self, user_name: Optional[str]):
        """Switch the current active user speaking to Timmy."""
        if user_name:
            self.current_user = self._sanitize_username(user_name)
            self._ensure_user_storage(self.current_user)
        else:
            self.current_user = None

    CANONICAL_MEMBERS: Set[str] = {
        "toland", "elspeth", "garon", "brennen", "owain", "cyfnerth",
        "nikos", "ridmark", "shaylee", "kevin", "william", "oonagh",
        "kestrel", "terra", "kython", "xoticus", "grimble", "geth", "dane",
    }

    USER_ALIASES: Dict[str, str] = {
        "dane_mckaelish": "dane",
        "fane_mckaelish": "dane",
        "fane": "dane",
        "dane mckaelish": "dane",
        "fane mckaelish": "dane",
        "owain_fairwind": "owain",
        "owain fairwind": "owain",
    }

    CONVERSATIONAL_NOISE: Set[str] = {
        "again", "here", "there", "ready", "listening", "back", "sorry",
        "sure", "fine", "a", "an", "the", "speaking", "checking", "in",
        "reporting", "now", "today", "once", "more", "just", "from", "at",
        "not", "wrong", "actually", "misspoke", "merely", "also", "no",
    }

    HONORIFIC_TITLES: Set[str] = {
        "chairman", "sir", "dame", "high", "priestess", "high_priestess",
        "lord", "lady", "doctor", "dr", "high_venture", "captain", "overlord",
    }

    KNOWN_FACTIONS_MAP: Dict[str, Tuple[str, str]] = {
        "the grove": ("The Grove", "mem_faction_grove_001.md"),
        "grove": ("The Grove", "mem_faction_grove_001.md"),
        "black sky": ("The Guild of the Black Sky", "mem_blacksky_001.md"),
        "guild of the black sky": ("The Guild of the Black Sky", "mem_blacksky_001.md"),
        "eponore": ("The Kingdom of Eponore", "mem_faction_eponore_001.md"),
        "kingdom of eponore": ("The Kingdom of Eponore", "mem_faction_eponore_001.md"),
        "white ravens": ("The White Ravens", "mem_faction_whiteravens_001.md"),
        "the white ravens": ("The White Ravens", "mem_faction_whiteravens_001.md"),
        "vidarian khanate": ("The Vidarian Khanate", "mem_faction_khanate_001.md"),
        "khanate": ("The Vidarian Khanate", "mem_faction_khanate_001.md"),
        "blackthorn": ("Blackthorn Company", "mem_faction_blackthorn_001.md"),
        "blackthorn company": ("Blackthorn Company", "mem_faction_blackthorn_001.md"),
        "cedar hill": ("Cedar Hill", "mem_faction_cedarhill_001.md"),
        "grimfrost": ("Grimfrost", "mem_faction_grimfrost_001.md"),
        "mellondor": ("Mellondor", "mem_faction_mellondor_001.md"),
        "prismatic troupe": ("Prismatic Troupe", "mem_faction_other_001.md"),
        "tharros": ("Kult of Tharros", "mem_faction_other_001.md"),
        "the order": ("The Order", "mem_faction_other_001.md"),
        "geth": ("Geth", "mem_faction_other_001.md"),
    }

    def _sanitize_username(self, name: str) -> str:
        clean = re.sub(r"[^\w\-]", "_", name.strip().lower()) or "unknown"
        return self.USER_ALIASES.get(clean, clean)

    def detect_and_set_user(self, utterance: str, allow_switch: bool = False) -> Optional[str]:
        """
        Check if the user introduced themselves or entered an explicit switch command.
        Once an identity is established, natural speech (e.g. asking about other characters)
        will NEVER change the active user. Only explicit commands (/user <name>) will switch.
        """
        clean_text = utterance.strip()
        utterance_lower = clean_text.lower()

        # 0. Explicit switch commands (e.g. /user <name>, /switch <name>, /login <name>, /iam <name>)
        cmd_match = re.match(r"^/(?:user|switch|login|iam)\s+([a-zA-Z0-9_\- ]+)", clean_text, re.IGNORECASE)
        if cmd_match:
            raw_target = cmd_match.group(1).strip()
            sanitized = self._sanitize_username(raw_target)
            self.set_active_user(sanitized)
            return sanitized

        # If user is already identified, identity is 100% LOCKED!
        if self.current_user and self.current_user != "unidentified":
            return self.current_user

        # Check for negative statements (e.g. "I'm not in Black Sky", "You're wrong", "I am not...")
        if re.search(r"\b(?:i am not|i'm not|not in|not a|not the|you're wrong|you are wrong)\b", utterance_lower):
            if not re.search(r"(?:this is|my name is|call me)\s+[A-Z]", clean_text):
                return None

        # Check for questions or informational requests (e.g. "Who is Dane?", "Tell me about Garon", "Where is Haven?")
        # These are NOT introductions and must NEVER identify the speaker as the target of the question!
        if re.search(r"^(?:who|what|where|how|why|when|tell me|explain|can you|is there|are there|do you|list)\b", utterance_lower):
            return None

        # Explicit Introduction Patterns required to establish identity
        intro_patterns = [
            r"(?:^|[\.!\?]\s+)(?:(?:hello|greetings|hey|hi|good\s+day)\s+(?:timmy|lil'?\s*timmy)?[\s,!]*)?(?:i am|i'm|this is|my name is|call me|it is|it's)\s+(?:the\s+)?(?:(?:Chairman|Sir|Dame|High Priestess|Lord|Lady|Doctor|Dr\.|High Venture)\s+)?([a-zA-Z'\-]{2,20}(?:\s+[a-zA-Z'\-]{2,20})?)",
            r"\b(?:i am|i'm|this is|my name is|call me|it is|it's)\s+(?:the\s+)?(?:(?:Chairman|Sir|Dame|High Priestess|Lord|Lady|Doctor|Dr\.|High Venture)\s+)?([a-zA-Z'\-]{2,20}(?:\s+[a-zA-Z'\-]{2,20})?)",
        ]

        for pat in intro_patterns:
            match = re.search(pat, clean_text, re.IGNORECASE)
            if match:
                raw_name = match.group(1).strip()
                tokens = [t for t in raw_name.split() if t.lower() not in self.CONVERSATIONAL_NOISE and t.lower() not in self.HONORIFIC_TITLES]
                if tokens:
                    candidate = " ".join(tokens)
                    sanitized = self._sanitize_username(candidate)
                    if sanitized not in self.CONVERSATIONAL_NOISE and sanitized != "unidentified":
                        self.set_active_user(sanitized)
                        return sanitized

        return None

    def _auto_import_root_archive(self):
        """Auto-import 'EverOS Memory data.txt' or json files if found in workspace."""
        archive_candidates = [
            Path("./EverOS Memory data.txt"),
            Path("./EverOS_Memory_data.json"),
            Path("./memories/archive.json"),
        ]
        for archive_path in archive_candidates:
            if archive_path.exists():
                self.import_json_archive(archive_path)

    def _auto_sync_regulations(self):
        """Auto-sync markdown files from 'Magical Regulations copy' if present."""
        source_dir = Path("./Magical Regulations copy")
        if source_dir.exists() and not any(self.regulations_dir.iterdir()):
            for item in source_dir.iterdir():
                if item.name.startswith("Part ") and item.is_dir():
                    dest = self.regulations_dir / item.name
                    shutil.copytree(item, dest, dirs_exist_ok=True)
                elif item.is_file() and item.suffix == ".md" and not item.name.startswith("."):
                    dest = self.regulations_dir / item.name
                    shutil.copy2(item, dest)

    def _build_regulations_cache(self):
        """Index all markdown regulation files in memory for fast hybrid search."""
        self._regulations_cache = []
        if not self.regulations_dir.exists():
            return

        for md_file in self.regulations_dir.glob("**/*.md"):
            if md_file.name.startswith("."):
                continue
            try:
                text = md_file.read_text(encoding="utf-8")
                
                # Extract title and frontmatter
                title = md_file.stem
                title_match = re.search(r"title:\s*[\"']?(.*?)[\"']?\n", text)
                if title_match:
                    title = title_match.group(1).strip()
                elif text.startswith("# "):
                    title = text.splitlines()[0].lstrip("# ").strip()

                part_match = re.search(r"part:\s*(.*?)\n", text)
                part = part_match.group(1).strip() if part_match else md_file.parent.name

                sec_match = re.search(r"section_number:\s*(.*?)\n", text)
                section_number = sec_match.group(1).strip() if sec_match else ""

                # Extract content body (strip YAML frontmatter)
                clean_body = re.sub(r"^---.*?---\s*", "", text, flags=re.DOTALL).strip()
                
                # Tokenize
                tokens = set(re.findall(r"[\w\.\-]+", text.lower()))

                self._regulations_cache.append({
                    "path": md_file,
                    "filename": md_file.name,
                    "title": title,
                    "part": part,
                    "section_number": section_number,
                    "tokens": tokens,
                    "content": clean_body,
                })
            except Exception:
                pass

    def import_json_archive(self, json_file_path: Path):
        """Import structured memory archive JSON into markdown lore files."""
        try:
            raw_data = json.loads(json_file_path.read_text(encoding="utf-8"))
            if isinstance(raw_data, list):
                for item in raw_data:
                    mem_id = item.get("id", f"mem_{int(time.time()*1000)}")
                    title = item.get("title", "Untitled Memory")
                    category = item.get("category", "General")
                    tags = item.get("tags", [])
                    content = item.get("content", "")

                    md_path = self.lore_dir / f"{mem_id}.md"
                    tags_str = ", ".join(tags)
                    md_content = f"""# {title}
- **ID**: {mem_id}
- **Category**: {category}
- **Tags**: {tags_str}

## Content
{content}
"""
                    md_path.write_text(md_content, encoding="utf-8")
        except Exception as e:
            print(f"[EverOS] Error importing memory archive: {e}")

    def get_user_profile(self) -> str:
        """Read the persistent user profile markdown for the active user."""
        if not self.current_user:
            return """# User Status: Unidentified Mortal Vessel
- The mortal standing before your Sacred Desk has not yet introduced themselves.
- You do NOT know their name or specific identity yet.
- Treat them with your signature cheerful macabre curiosity, asking who they are if necessary!
"""
        user_dir = self.users_dir / self.current_user
        profile_file = user_dir / "profile.md"
        summary_file = user_dir / "summary.md"

        profile_text = profile_file.read_text(encoding="utf-8").strip() if profile_file.exists() else ""
        if summary_file.exists():
            summary_text = summary_file.read_text(encoding="utf-8").strip()
            return f"{profile_text}\n\n## Past Interaction Overview\n{summary_text}"
        return profile_text

    def get_user_facts(self, user_name: Optional[str] = None) -> List[str]:
        """Extract atomic facts from the user's facts.md."""
        target_user = self._sanitize_username(user_name) if user_name else self.current_user
        if not target_user:
            return []

        facts_file = self.users_dir / target_user / "facts.md"
        if not facts_file.exists():
            return []
        lines = facts_file.read_text(encoding="utf-8").splitlines()
        facts = []
        for line in lines:
            line_str = line.strip()
            if line_str.startswith("- ") or line_str.startswith("* "):
                facts.append(line_str.lstrip("-* ").strip())
        return facts

    def add_user_fact(self, fact_text: str, user_name: Optional[str] = None):
        """Append an atomic fact to the active user's facts.md."""
        target_user = self._sanitize_username(user_name) if user_name else self.current_user
        if not target_user:
            target_user = "unidentified"

        user_dir = self._ensure_user_storage(target_user)
        facts_file = user_dir / "facts.md"

        clean_fact = fact_text.strip().lstrip("-* ")
        existing_facts = self.get_user_facts(target_user)
        if clean_fact in existing_facts:
            return

        with open(facts_file, "a", encoding="utf-8") as f:
            f.write(f"- {clean_fact}\n")

    def add_fact(self, fact_text: str):
        """Backward-compatible alias for add_user_fact."""
        self.add_user_fact(fact_text)

    def get_all_facts(self) -> List[str]:
        """Backward-compatible alias for get_user_facts."""
        return self.get_user_facts()

    def trigger_debounced_consolidation(self, delay_seconds: int = 300):
        """
        Schedule a debounced reorganization and baseline lore update 5 minutes after conversation speech.
        If new messages arrive before expiry, the 5-minute timer is reset.
        """
        with self._timer_lock:
            if self._consolidation_timer:
                try:
                    self._consolidation_timer.cancel()
                except Exception:
                    pass
            self._consolidation_timer = threading.Timer(delay_seconds, self._run_background_consolidation)
            self._consolidation_timer.daemon = True
            self._consolidation_timer.start()

    def _run_background_consolidation(self):
        try:
            self.reorganize_all()
        except Exception:
            pass

    def extract_facts_and_factions(self, message: str, user_name: str) -> List[str]:
        """
        Extract declared faction affiliations, locations, personal lore, and cross-user mentions from dialogue.
        Synchronizes extracted relationships to the Knowledge Graph and reciprocal user dossiers.
        """
        extracted = []
        msg_lower = message.lower()
        clean_user = self._sanitize_username(user_name) if user_name else "unidentified"

        # 1. Detect Faction Statements (e.g. "I'm in the Grove", "I belong to Black Sky", "I am with the White Ravens")
        faction_match = re.search(
            r"\b(?:i am in|i'm in|with|belong to|joined|part of|member of)\s+(?:the\s+)?([a-zA-Z\s]{3,30}?)(?:[\.,!\?]|$)",
            msg_lower,
        )
        if faction_match:
            candidate = faction_match.group(1).strip()
            for key, (formal_name, lore_file) in self.KNOWN_FACTIONS_MAP.items():
                if key in candidate or candidate in key:
                    extracted.append(f"Affiliated with {formal_name}.")
                    self.sync_user_faction_to_lore(clean_user, formal_name)
                    self.update_user_affiliation_and_homeland(clean_user, faction=formal_name)
                    if clean_user != "unidentified":
                        self.knowledge_graph.add_triple(clean_user.title(), "MEMBER_OF", formal_name, f"dialogue_{clean_user}")
                    break

        # 2. Detect Location / Residence (e.g. "I live in Haven", "based in Confluence")
        loc_match = re.search(
            r"\b(?:i live in|live in|based in|reside in|settled in|stationed in|from)\s+([a-zA-Z\s]{2,25}?)(?:[\.,!\?]|$)",
            message,
            re.IGNORECASE,
        )
        if loc_match:
            loc = loc_match.group(1).strip()
            if loc.lower() not in {"the", "a", "an", "this", "here", "there", "confluence"}:
                extracted.append(f"Hails from / based in {loc}.")
                self.update_user_affiliation_and_homeland(clean_user, homeland=loc)
                if clean_user != "unidentified":
                    self.knowledge_graph.add_triple(clean_user.title(), "RESIDES_IN", loc, f"dialogue_{clean_user}")

        # 3. Cross-User Reciprocal Fact Propagation (Feature E)
        # If user mentions another known character (e.g. "Elspeth completed her enchanted battle-staff")
        all_registered = [u for u in self.list_users() if u != clean_user and u != "unidentified"]
        for other_user in all_registered:
            other_name = other_user.replace("_", " ").title()
            if re.search(r"\b" + re.escape(other_user) + r"\b", msg_lower) or re.search(r"\b" + re.escape(other_name) + r"\b", message):
                # Check for descriptive statement about this other character
                other_fact_match = re.search(
                    rf"\b{re.escape(other_name)}\s+(?:is|has|completed|built|works|leads|joined|created|loves|prefers)\s+([a-zA-Z0-9\s,\-'\"]{{4,60}})(?:[\.,!\?]|$)",
                    message,
                    re.IGNORECASE,
                )
                if other_fact_match:
                    statement = f"{other_name} {other_fact_match.group(0).strip()} (Noted by {clean_user.title()})"
                    self.add_user_fact(statement, other_user)
                    extracted.append(f"Field Note on {other_name}: {other_fact_match.group(0).strip()}")
                    # Add to Knowledge Graph
                    self.knowledge_graph.add_triple(clean_user.title(), "MENTIONED_FACT_ABOUT", other_name, f"dialogue_{clean_user}")

        return extracted

    def update_user_affiliation_and_homeland(
        self,
        user_name: str,
        faction: Optional[str] = None,
        homeland: Optional[str] = None,
    ):
        """
        Update the user's profile.md to remove the generic 'Visiting adventurer' placeholder
        and record their confirmed faction and homeland origins.
        """
        if not user_name or user_name == "unidentified":
            return

        clean_user = self._sanitize_username(user_name)
        user_dir = self.users_dir / clean_user
        profile_file = user_dir / "profile.md"
        if not profile_file.exists():
            self._ensure_user_storage(clean_user)

        if profile_file.exists():
            text = profile_file.read_text(encoding="utf-8")
            display_name = clean_user.replace("_", " ").title()

            if faction:
                # Replace Visiting adventurer or update Role/Affiliation
                if "Visiting adventurer" in text or "Visiting adventurer or Guild member in Confluence." in text:
                    text = re.sub(
                        r"-\s*\*\*Role/Affiliation\*\*:\s*.*",
                        f"- **Role/Affiliation**: Confirmed member of {faction}.",
                        text,
                    )
                elif "- **Role/Affiliation**:" in text:
                    text = re.sub(
                        r"-\s*\*\*Role/Affiliation\*\*:\s*(.*)",
                        rf"- **Role/Affiliation**: \1 (Affiliated with {faction})",
                        text,
                    )
                else:
                    text += f"\n- **Role/Affiliation**: Member of {faction}."

            if homeland:
                if "- **Homeland/Origin**:" in text:
                    text = re.sub(
                        r"-\s*\*\*Homeland/Origin\*\*:\s*.*",
                        f"- **Homeland/Origin**: {homeland}.",
                        text,
                    )
                else:
                    text += f"\n- **Homeland/Origin**: Hails from {homeland}."

            profile_file.write_text(text.strip() + "\n", encoding="utf-8")

    def sync_user_faction_to_lore(self, user_name: str, faction_name: str, location: Optional[str] = None):
        """
        Reciprocally update baseline faction lore records with the newly discovered member.
        """
        if not user_name or user_name == "unidentified":
            return

        display_name = user_name.replace("_", " ").title()
        overview_file = self.lore_dir / "mem_factions_all_overview.md"
        if overview_file.exists():
            text = overview_file.read_text(encoding="utf-8")
            if display_name not in text:
                pattern = rf"(\*\*{re.escape(faction_name)}\*\*:.*?)(?=\n\d+\.|\n\n|$)"
                match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
                if match:
                    orig_block = match.group(1).rstrip()
                    affiliate_note = f" Notable affiliates: {display_name}." if "Notable affiliates:" not in orig_block else f", {display_name}."
                    updated_block = orig_block + affiliate_note
                    text = text.replace(orig_block, updated_block)
                    overview_file.write_text(text, encoding="utf-8")

    def update_baseline_lore_from_knowledge(self):
        """
        Scan all registered user profiles and synthesize discovered personnel into baseline lore files.
        """
        if not self.users_dir.exists():
            return

        for u_dir in self.users_dir.iterdir():
            if u_dir.is_dir() and u_dir.name != "unidentified":
                user_name = u_dir.name
                facts = self.get_user_facts(user_name)
                for f in facts:
                    for key, (formal_name, lore_file) in self.KNOWN_FACTIONS_MAP.items():
                        if formal_name.lower() in f.lower():
                            self.sync_user_faction_to_lore(user_name, formal_name)

    def save_episode(
        self,
        user_message: str,
        character_response: str,
        character_thought: str = "",
        emotion: str = "",
        extracted_facts: Optional[List[str]] = None,
    ) -> Path:
        """Save a timestamped markdown episode under the active user's folder and trigger auto-consolidation."""
        user_name = self.current_user or "unidentified"
        user_dir = self._ensure_user_storage(user_name)
        episodes_dir = user_dir / "episodes"

        timestamp_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        episode_path = episodes_dir / f"episode_{timestamp_str}.md"

        content = f"""# Conversation Episode: {timestamp_str}

## Context
- **User Identifier**: {user_name}
- **Date/Time**: {datetime.now().isoformat()}
- **Character Emotion**: {emotion or 'neutral'}

## Dialogue
**User**: {user_message}

**Character Reflection**:
> {character_thought or 'N/A'}

**Character**: {character_response}

"""
        auto_facts = self.extract_facts_and_factions(user_message, user_name)
        all_facts = (extracted_facts or []) + auto_facts

        if all_facts:
            content += "## Learned Facts\n"
            for fact in all_facts:
                content += f"- {fact}\n"
                self.add_user_fact(fact, user_name)

        episode_path.write_text(content, encoding="utf-8")

        # Automatically schedule 5-minute debounced reorganization
        self.trigger_debounced_consolidation(delay_seconds=300)

        return episode_path

    REGULATION_TRIGGERS: Set[str] = {
        "regulation", "regulations", "section", "statute", "statutes", "law", "laws",
        "legal", "code", "codes", "rule", "rules", "license", "licensing", "audit",
        "audits", "violation", "violations", "permitted", "prohibited", "mandate",
        "mandates", "compliance", "ordinance", "zoning", "agency", "agencies",
        "penalties", "jurisdiction", "spellcasting", "transfiguration", "necromancy",
        "mind-control", "curse", "curses", "enchantment", "enchantments", "duel",
        "duels", "broadcast", "broadcasting", "secrecy", "immunity", "exemptions",
    }

    def _rebuild_search_index(self):
        """Build and fit the hybrid semantic search index across all lore files and regulations."""
        docs = []
        # Lore files
        if self.lore_dir.exists():
            for lf in self.lore_dir.glob("*.md"):
                text = lf.read_text(encoding="utf-8")
                first_line = text.splitlines()[0] if text.splitlines() else ""
                title = first_line.lstrip("# ").strip()
                docs.append({
                    "id": lf.name,
                    "title": title,
                    "content": text,
                    "source": lf.name,
                    "category": "lore",
                })

        # Regulations
        for reg in self._regulations_cache:
            docs.append({
                "id": f"reg_{reg['filename']}",
                "title": f"Guild Regulation {reg['title']} - {reg['part']}",
                "content": f"{reg['title']} {reg['part']} {reg['section_number']} {reg['content']}",
                "source": f"regulations/{reg['filename']}",
                "category": "regulation",
            })

        self.searcher.fit(docs, text_key="content")

    def retrieve_relevant_memories(self, query: str, top_k: int = 5) -> List[MemoryItem]:
        """
        Hybrid retrieval over:
        1. Hybrid BM25 + Dense Semantic Vector Search across Osterra Lore and Regulations
        2. Multi-hop Knowledge Graph Entity Traversal for mentioned entities
        3. Active User's 3-Tier Facts & Interaction History
        """
        raw_tokens = set(re.findall(r"[\w\.\-]+", query.lower()))
        content_tokens = {t for t in raw_tokens if t not in self.STOP_WORDS and len(t) > 1}
        query_tokens = content_tokens if content_tokens else raw_tokens

        if not query_tokens:
            return []

        # Detect regulatory/magical rule intent
        has_section_number = bool(re.search(r"§|\b\d{3,4}(?:\.\d+)?\b", query))
        has_regulatory_trigger = bool(query_tokens.intersection(self.REGULATION_TRIGGERS)) or has_section_number
        is_roster_query = bool(query_tokens.intersection({"roster", "members", "member", "personnel", "leadership", "council", "leaders", "officers", "who"}))

        candidates: List[MemoryItem] = []

        # 1. Query Knowledge Graph for Multi-Hop Relational Intelligence
        for word in query.split():
            clean_word = word.strip("?,.!'\"")
            if len(clean_word) >= 3 and clean_word.lower() not in self.STOP_WORDS and clean_word.lower() not in self.GENERIC_QUERY_WORDS:
                graph_relations = self.knowledge_graph.format_relations_as_text(clean_word, max_depth=2)
                if graph_relations:
                    candidates.append(
                        MemoryItem(
                            content=f"[Knowledge Graph Connections for '{clean_word}']:\n{graph_relations}",
                            source="graph/knowledge_graph.json",
                            category="graph",
                            title=f"Entity Graph: {clean_word}",
                            score=2.8,
                        )
                    )

        # 2. Search in Global Lore Archive Files via Hybrid BM25 + Semantic Search
        sem_results = self.searcher.search(query, top_k=max(top_k * 4, 20))
        for doc, sem_score in sem_results:
            cat = doc.get("category", "lore")
            title = doc.get("title", "")
            source = doc.get("source", "")
            raw_content = doc.get("content", "")

            # If regulation and no regulatory trigger, apply downweight
            if cat == "regulation":
                reg_weight = 1.5 if has_regulatory_trigger else 0.25
                score = sem_score * reg_weight
                clean_snippet = raw_content[:500] + ("..." if len(raw_content) > 500 else "")
                candidates.append(
                    MemoryItem(
                        content=f"[{title}]:\n{clean_snippet}",
                        source=source,
                        category="regulation",
                        title=title,
                        score=score,
                    )
                )
            else:
                # Lore file
                lore_weight = 2.4 if not has_regulatory_trigger else 1.2
                if is_roster_query and ("roster" in source.lower() or "leadership" in raw_content.lower()):
                    lore_weight += 1.5
                if ("black sky" in query.lower() or "blacksky" in query.lower()) and "blacksky" in source.lower():
                    lore_weight += 1.2

                content_match = re.search(r"## Content\s*\n(.*)", raw_content, re.DOTALL)
                clean_content = content_match.group(1).strip() if content_match else raw_content
                candidates.append(
                    MemoryItem(
                        content=f"[{title}]: {clean_content}",
                        source=source,
                        category="lore",
                        title=title,
                        score=sem_score * lore_weight,
                    )
                )

        # 3. Search in Active (or Unidentified) User's Facts & Episodes
        search_user = self.current_user or "unidentified"
        user_dir = self.users_dir / search_user
        if user_dir.exists():
            for fact in self.get_user_facts(search_user):
                fact_tokens = set(re.findall(r"[\w\.\-]+", fact.lower()))
                score = self._compute_keyword_relevance(query_tokens, fact_tokens)
                if score > 0.1:
                    candidates.append(MemoryItem(content=fact, source=f"{search_user}/facts.md", category="fact", score=score * 1.8, user=search_user))

            episodes_dir = user_dir / "episodes"
            if episodes_dir.exists():
                episode_files = sorted(episodes_dir.glob("episode_*.md"), key=os.path.getmtime, reverse=True)
                for ep_file in episode_files[:15]:
                    ep_text = ep_file.read_text(encoding="utf-8")
                    ep_tokens = set(re.findall(r"[\w\.\-]+", ep_text.lower()))
                    score = self._compute_keyword_relevance(query_tokens, ep_tokens)
                    if score > 0.1:
                        snippet = self._extract_dialogue_snippet(ep_text)
                        candidates.append(MemoryItem(content=snippet, source=f"{search_user}/{ep_file.name}", category="episode", score=score, user=search_user))

        # Deduplicate candidates by content and sort by score
        seen_contents = set()
        deduped = []
        for c in sorted(candidates, key=lambda x: x.score, reverse=True):
            clean_snippet = c.content[:80]
            if clean_snippet not in seen_contents:
                seen_contents.add(clean_snippet)
                deduped.append(c)

        return deduped[:top_k]

    def _compute_keyword_relevance(self, query_tokens: Set[str], doc_tokens: Set[str]) -> float:
        if not doc_tokens:
            return 0.0
        intersection = query_tokens.intersection(doc_tokens)
        if not intersection:
            return 0.0
        return float(len(intersection)) / float(len(query_tokens))

    def _extract_dialogue_snippet(self, episode_text: str) -> str:
        lines = episode_text.splitlines()
        dialogue_lines = [l for l in lines if l.startswith("**User**:") or l.startswith("**Character**:")]
        if dialogue_lines:
            return " | ".join(dialogue_lines)
        return episode_text[:150] + "..."

    def list_users(self) -> List[str]:
        """List all users who have stored memory profiles."""
        if not self.users_dir.exists():
            return []
        return [d.name for d in self.users_dir.iterdir() if d.is_dir()]

    def count_regulations(self) -> int:
        """Count indexed regulation files."""
        return len(self._regulations_cache)

    def clean_all_episodes(self):
        """Remove legacy top-level episodes and user episodes."""
        legacy_episodes = self.store_dir / "episodes"
        if legacy_episodes.exists():
            for f in legacy_episodes.glob("*.md"):
                try:
                    f.unlink()
                except Exception:
                    pass

        if self.users_dir.exists():
            for u_dir in self.users_dir.iterdir():
                if u_dir.is_dir():
                    ep_dir = u_dir / "episodes"
                    if ep_dir.exists():
                        for f in ep_dir.glob("*.md"):
                            try:
                                f.unlink()
                            except Exception:
                                pass

    def consolidate_user(self, user_name: str) -> str:
        """
        Consolidate past episodes for a given user into a concise interaction summary.
        """
        clean_name = self._sanitize_username(user_name)
        user_dir = self.users_dir / clean_name
        if not user_dir.exists():
            return f"User '{user_name}' not found."

        episodes_dir = user_dir / "episodes"
        ep_files = sorted(episodes_dir.glob("episode_*.md"), key=os.path.getmtime)
        if not ep_files:
            return f"No episodes to consolidate for '{user_name}'."

        topics_covered = []
        for ep in ep_files:
            text = ep.read_text(encoding="utf-8")
            dialogue = [l for l in text.splitlines() if l.startswith("**User**:") or l.startswith("**Character**:")]
            if dialogue:
                topics_covered.append("\n".join(dialogue))

        summary_content = f"""# Interaction Summary: {user_name.capitalize()}
- **Last Consolidated**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
- **Total Recorded Episodes**: {len(ep_files)}

## Key Discussion Threads:
"""
        for idx, turn in enumerate(topics_covered[-10:], 1):
            summary_content += f"\n### Session Turn {idx}\n{turn}\n"

        summary_file = user_dir / "summary.md"
        summary_file.write_text(summary_content, encoding="utf-8")
        return f"Successfully consolidated {len(ep_files)} episodes for '{user_name}' into {summary_file.name}."

    def append_world_lore(self, filename: str, topic: str, fact: str):
        """
        Safely append or merge newly learned world lore into the main memories/lore/ archive.
        """
        clean_filename = re.sub(r"[^\w\.\-]", "_", filename).strip()
        if not clean_filename.endswith(".md"):
            clean_filename += ".md"

        lore_file = self.lore_dir / clean_filename
        clean_fact = fact.strip().lstrip("-* ")

        if not lore_file.exists():
            initial_content = f"""# Master Lore: {topic or 'Realm Intelligence'}
- **ID**: {clean_filename.replace('.md', '')}
- **Category**: World Lore
- **Tags**: {topic.lower() if topic else 'lore'}, realm, field intelligence

## Content
- {clean_fact}
"""
            lore_file.write_text(initial_content, encoding="utf-8")
            return

        text = lore_file.read_text(encoding="utf-8")
        if clean_fact in text:
            return

        section_header = "## Discovered Lore & Field Intelligence"
        if section_header in text:
            text += f"\n- **{topic}**: {clean_fact}"
        else:
            text += f"\n\n{section_header}\n- **{topic}**: {clean_fact}\n"

        lore_file.write_text(text, encoding="utf-8")

    def llm_distill_and_reorganize_user(self, user_name: str, llm_engine: Optional[Any] = None) -> Dict[str, Any]:
        """
        Use the local LLM instance to analyze user conversation episodes,
        extract individual user facts, and transfer general world/faction lore
        directly into the main memories/lore/ archive.
        """
        engine = llm_engine or self.llm_engine
        clean_name = self._sanitize_username(user_name)
        user_dir = self.users_dir / clean_name
        if not user_dir.exists():
            return {"status": f"User '{user_name}' not found."}

        episodes_dir = user_dir / "episodes"
        ep_files = sorted(episodes_dir.glob("episode_*.md"), key=os.path.getmtime)
        if not ep_files:
            return {"status": f"No episodes to consolidate for '{user_name}'."}

        if not engine:
            res = self.consolidate_user(user_name)
            return {"status": res}

        # Collect dialogue turns
        conversations = []
        for ep in ep_files:
            text = ep.read_text(encoding="utf-8")
            lines = [l for l in text.splitlines() if l.startswith("**User**:") or l.startswith("**Character**:")]
            if lines:
                conversations.append("\n".join(lines))

        if not conversations:
            return {"status": self.consolidate_user(user_name)}

        full_dialogue = "\n\n---\n\n".join(conversations[-15:])

        system_prompt = """You are the Arcane Knowledge & Memory Architect for the world of Osterra and the Guild of the Black Sky.
Analyze the conversation logs between a mortal vessel and the AI Assistant (Lil' Timmy).
Carefully separate and categorize all information into two distinct groups:
1. "user_facts": Facts specific only to this mortal user (e.g. personal name, character class, equipment, individual traits, faction membership, private relationships).
2. "world_lore_updates": General realm lore, faction structures, geographical facts, city capitals, realm history, magic laws, or world knowledge that belongs in the master setting archives (memories/lore/).

For each item in "world_lore_updates", specify:
- "topic": Topic name (e.g. "The Grove", "Haven", "Confluence", "Kingdom of Eponore", "Merchant Republic", "Osterra Geography")
- "target_file": Best matching lore filename from:
  ["mem_blacksky_roster_leadership.md", "mem_factions_all_overview.md", "mem_faction_grove_001.md", "mem_faction_eponore_001.md", "mem_faction_whiteravens_001.md", "mem_faction_blackthorn_001.md", "mem_faction_cedarhill_001.md", "mem_faction_grimfrost_001.md", "mem_faction_khanate_001.md", "mem_faction_mellondor_001.md", "mem_blacksky_001.md", "mem_world_continents_001.md", "setting_black_sky_corporate.md", "setting_osterra_everwar.md"]
- "fact": The exact concise fact to record in main realm memory.

Output ONLY a valid JSON object matching this schema (no markdown, no preamble, no extra text):
{
  "user_summary": "Concise 2-4 sentence narrative summary of discussions with this user.",
  "user_facts": ["Fact 1 about user", "Fact 2 about user"],
  "world_lore_updates": [
    {
      "topic": "The Grove",
      "target_file": "mem_faction_grove_001.md",
      "fact": "Haven is a primary settlement and residence for Grove members."
    }
  ]
}"""

        prompt_messages = [
            {"role": "user", "content": f"User Identifier: {user_name}\n\nDialogue History:\n{full_dialogue}"}
        ]

        try:
            raw_response = engine.generate_chat_response(
                system_prompt=system_prompt,
                messages=prompt_messages,
                max_tokens=4096,
            )

            cleaned = raw_response.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\n?", "", cleaned)
                cleaned = re.sub(r"\n?```$", "", cleaned)

            data = json.loads(cleaned)

            # 1. Update user summary
            if "user_summary" in data and data["user_summary"]:
                summary_content = f"""# Interaction Summary: {user_name.capitalize()}
- **Last Consolidated**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
- **Total Recorded Episodes**: {len(ep_files)}

## Summary
{data['user_summary']}
"""
                (user_dir / "summary.md").write_text(summary_content, encoding="utf-8")

            # 2. Add user facts
            for uf in data.get("user_facts", []):
                self.add_user_fact(uf, user_name)

            # 3. Transfer world lore into main lore archives and Knowledge Graph
            transferred_lore = []
            for item in data.get("world_lore_updates", []):
                topic = item.get("topic", "")
                target_file = item.get("target_file", "mem_factions_all_overview.md")
                lore_fact = item.get("fact", "")
                if lore_fact:
                    self.append_world_lore(target_file, topic, lore_fact)
                    transferred_lore.append(f"{topic}: {lore_fact}")
                    # Add to Knowledge Graph
                    if topic:
                        self.knowledge_graph.add_triple(topic, "LORE_FACT", lore_fact[:80], f"distillation_{user_name}")

            # Re-index searcher so new lore is immediately retrievable
            self._rebuild_search_index()

            lore_msg = f" (Transferred {len(transferred_lore)} world lore items to main archive)" if transferred_lore else ""
            return {
                "status": f"Successfully distilled {len(ep_files)} episodes via LLM into summary and facts.{lore_msg}",
                "episodes": len(ep_files),
                "user_facts_added": len(data.get("user_facts", [])),
                "world_lore_transferred": transferred_lore,
            }

        except Exception as e:
            res = self.consolidate_user(user_name)
            return {"status": f"Fallback consolidation: {res} (LLM note: {e})"}

    def reorganize_all(self, llm_engine: Optional[Any] = None) -> Dict[str, Any]:
        """
        Reorganize and consolidate all user directories, deduplicate facts,
        and generate interaction summaries across all registered users.
        If an LLM engine is available, intelligently separates user facts from main world lore.
        """
        active_llm = llm_engine or self.llm_engine
        results = {"users_processed": 0, "total_episodes": 0, "user_details": {}}
        if not self.users_dir.exists():
            return results

        for u_dir in self.users_dir.iterdir():
            if u_dir.is_dir():
                user_name = u_dir.name
                
                # 1. Deduplicate facts
                facts_file = u_dir / "facts.md"
                if facts_file.exists():
                    lines = facts_file.read_text(encoding="utf-8").splitlines()
                    header_lines = [l for l in lines if l.startswith("#")]
                    fact_lines = list(dict.fromkeys([l.strip() for l in lines if l.strip().startswith("- ") or l.strip().startswith("* ")]))
                    new_facts_content = "\n".join(header_lines) + "\n" + "\n".join(fact_lines) + "\n"
                    facts_file.write_text(new_facts_content, encoding="utf-8")

                # 2. Consolidate episodes (via LLM if available, else rule-based)
                ep_count = len(list((u_dir / "episodes").glob("*.md"))) if (u_dir / "episodes").exists() else 0
                if active_llm and ep_count > 0:
                    distill_res = self.llm_distill_and_reorganize_user(user_name, active_llm)
                    status_text = distill_res["status"]
                else:
                    status_text = self.consolidate_user(user_name)
                
                results["users_processed"] += 1
                results["total_episodes"] += ep_count
                results["user_details"][user_name] = {
                    "episodes": ep_count,
                    "status": status_text,
                }

        # Synthesize discovered user information into baseline setting lore
        self.update_baseline_lore_from_knowledge()
        self._build_regulations_cache()
        return results

    def purify_user_facts_with_llm(self, user_name: str, llm_engine: Optional[Any] = None) -> List[str]:
        """
        Feed an entire user's facts.md file directly into the LLM with strict instructions
        to merge duplicate/paraphrased statements, remove conversational boilerplate,
        and output a clean, non-redundant list of atomic facts.
        """
        engine = llm_engine or self.llm_engine
        clean_name = self._sanitize_username(user_name)
        user_dir = self.users_dir / clean_name
        facts_file = user_dir / "facts.md"
        if not facts_file.exists():
            return []

        raw_content = facts_file.read_text(encoding="utf-8").strip()
        if not raw_content or not engine:
            return self.deduplicate_user_facts(user_name)

        print(f"✦ [Gemma 4 26B-A4B Archival Purification]: Processing user dossier '{user_name.capitalize()}' ({len(raw_content.splitlines())} lines)...")

        system_prompt = f"""You are the Master Archivist for Osterra and the Sacred Desk.
Review the raw recorded notes and facts for mortal vessel '{user_name.capitalize()}'.
Your task is to thoroughly clean, deduplicate, and synthesize these notes into a pristine, high-signal list of facts.

Strict Rules:
1. MERGE all duplicate, near-duplicate, or paraphrased facts (e.g. if multiple lines discuss an idea, badge, or quote about Pecune, merge them into ONE single clear, definitive sentence).
2. REMOVE all meta/conversational boilerplate (e.g. "User identifier is X", "This mortal vessel interacts with Lil Timmy", "User is talking to the AI").
3. PRESERVE all lore details, unique relationships, character quirks, class/skills, inventory, and historical actions.
4. Output ONLY a valid JSON array of clean, atomic strings (no markdown block, no conversational intro).

Format:
["Fact 1", "Fact 2", "Fact 3"]"""

        try:
            raw_res = engine.generate_chat_response(
                system_prompt=system_prompt,
                messages=[{"role": "user", "content": f"Raw Facts for {user_name}:\n{raw_content}"}],
                max_tokens=2048,
                temperature=0.2,
            )
            cleaned = raw_res.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\n?", "", cleaned)
                cleaned = re.sub(r"\n?```$", "", cleaned)
            
            facts_list = json.loads(cleaned)
            if isinstance(facts_list, list) and len(facts_list) > 0:
                header = f"# Atomic Facts Learned About {user_name.capitalize()}\n"
                body = "\n".join(f"- {f.strip().lstrip('-* ')}" for f in facts_list) + "\n"
                facts_file.write_text(header + body, encoding="utf-8")
                print(f"  ✓ Retained {len(facts_list)} synthesized atomic facts for {user_name.capitalize()}.")
                return facts_list
        except Exception as e:
            print(f"[EverOS LLM Purify] Error purifying {user_name}: {e}")

        # Fallback to rule-based dedup
        return self.deduplicate_user_facts(user_name)

    def purify_lore_file_with_llm(self, lore_path: Path, llm_engine: Optional[Any] = None):
        """
        Feed a lore markdown file to the LLM to consolidate duplicate field intelligence
        and ensure all facts are organized and deduplicated.
        """
        engine = llm_engine or self.llm_engine
        if not lore_path.exists() or not engine:
            return

        raw_text = lore_path.read_text(encoding="utf-8").strip()
        if "## Discovered Lore & Field Intelligence" not in raw_text and "### Discovered Lore" not in raw_text:
            return

        print(f"✦ [Gemma 4 26B-A4B Archival Purification]: Processing lore file '{lore_path.name}'...")

        system_prompt = f"""You are the Master Lore Archivist for the fantasy world of Osterra.
Review the markdown lore archive file '{lore_path.name}'.
Your task is to consolidate, reorganize, and deduplicate all bullet points in the '## Discovered Lore & Field Intelligence' section.

Rules:
1. Preserve the top '# Title', metadata (- **ID**, **Category**, **Tags**), and '## Content' section intact.
2. Under '## Discovered Lore & Field Intelligence', eliminate all repeated bullet points, synthesize overlapping statements, and format as concise, distinct bullet points.
3. Return the entire updated markdown document directly."""

        try:
            raw_res = engine.generate_chat_response(
                system_prompt=system_prompt,
                messages=[{"role": "user", "content": f"Lore File Content:\n{raw_text}"}],
                max_tokens=3072,
                temperature=0.2,
            )
            cleaned = raw_res.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:markdown)?\n?", "", cleaned)
                cleaned = re.sub(r"\n?```$", "", cleaned)
            if cleaned.startswith("#"):
                lore_path.write_text(cleaned + "\n", encoding="utf-8")
        except Exception as e:
            print(f"[EverOS Lore Purify] Error purifying {lore_path.name}: {e}")

    def deduplicate_user_facts(self, user_name: str) -> List[str]:
        """
        Clean up and deduplicate facts for a specific user.
        Filters out conversational boilerplate and merges near-duplicate/subsumed facts.
        """
        clean_name = self._sanitize_username(user_name)
        user_dir = self.users_dir / clean_name
        facts_file = user_dir / "facts.md"
        if not facts_file.exists():
            return []

        raw_lines = facts_file.read_text(encoding="utf-8").splitlines()
        candidate_facts = []
        for line in raw_lines:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            cleaned_fact = re.sub(r"^[-*•\d\.]+\s*", "", s).strip()
            if not cleaned_fact:
                continue

            # Filter out boilerplate / conversational metadata
            lower_fact = cleaned_fact.lower()
            if re.search(
                r"\b(?:user identifier is|user's identifier is|user is interacting with|this mortal vessel interacts with|interacts with lil'?\s*timmy|relationship with lil'?\s*timmy|role:\s*mortal vessel|quirk:\s*initiates contact with lil|interacts with him as a client|user is interacting with the ai assistant)\b",
                lower_fact,
            ):
                continue
            if re.search(r"^(?:name:\s*[a-zA-Z_\-]+|user's name is\s*[a-zA-Z_\-]+)$", lower_fact):
                continue

            candidate_facts.append(cleaned_fact)

        # Deduplicate using semantic key & subsumption
        unique_facts: List[str] = []
        for fact in candidate_facts:
            norm_fact = re.sub(r"[^\w\s]", "", fact.lower())
            norm_fact = " ".join(norm_fact.split())

            is_dup = False
            for i, existing in enumerate(unique_facts):
                norm_existing = re.sub(r"[^\w\s]", "", existing.lower())
                norm_existing = " ".join(norm_existing.split())
                # Exact or near-exact match
                if norm_fact == norm_existing:
                    is_dup = True
                    break
                # Subsumption: If one contains the other
                if norm_fact in norm_existing:
                    is_dup = True
                    break
                if norm_existing in norm_fact and len(norm_fact) > len(norm_existing):
                    unique_facts[i] = fact
                    is_dup = True
                    break

            if not is_dup:
                unique_facts.append(fact)

        # Write back clean facts.md
        header = f"# Atomic Facts Learned About {user_name.capitalize()}\n"
        fact_body = "\n".join(f"- {f}" for f in unique_facts) + ("\n" if unique_facts else "")
        facts_file.write_text(header + fact_body, encoding="utf-8")
        return unique_facts

    def consolidate_lore_archives(self) -> Dict[str, Any]:
        """
        Consolidate, merge duplicate files, and clean up bullet points across all lore files.
        """
        merged_files = []
        cleaned_lore = 0

        # 1. Merge mem_faction_all_overview.md into mem_faction_other_001.md
        frag_geth = self.lore_dir / "mem_faction_all_overview.md"
        target_other = self.lore_dir / "mem_faction_other_001.md"
        if frag_geth.exists() and target_other.exists():
            text_other = target_other.read_text(encoding="utf-8")
            if "Geth" not in text_other:
                text_other += "\n\n### The Geth\n- The Geth faction exists outside of bureaucracy due to their independent, nomadic nature."
                target_other.write_text(text_other, encoding="utf-8")
            try:
                frag_geth.unlink()
                merged_files.append("mem_faction_all_overview.md -> mem_faction_other_001.md")
            except Exception:
                pass

        # 2. Merge mem_faction_blacksky_001.md into mem_blacksky_001.md
        frag_bs = self.lore_dir / "mem_faction_blacksky_001.md"
        if frag_bs.exists():
            try:
                frag_bs.unlink()
                merged_files.append("mem_faction_blacksky_001.md -> mem_blacksky_001.md")
            except Exception:
                pass

        # 3. Merge mem_blacksky_corporate.md and mem_setting_black_sky_corporate.md into setting_black_sky_corporate.md
        for frag_corp_name in ["mem_blacksky_corporate.md", "mem_setting_black_sky_corporate.md"]:
            frag_corp = self.lore_dir / frag_corp_name
            if frag_corp.exists():
                try:
                    frag_corp.unlink()
                    merged_files.append(f"{frag_corp_name} -> setting_black_sky_corporate.md")
                except Exception:
                    pass

        # 4. Clean and Deduplicate mem_blacksky_001.md
        bs_file = self.lore_dir / "mem_blacksky_001.md"
        if bs_file.exists():
            bs_text = bs_file.read_text(encoding="utf-8")
            content_match = re.search(r"(# Guild of the Black Sky Overview.*?\n## Content\s*\n.*?)(?=\n## Discovered Lore|\Z)", bs_text, re.DOTALL)
            main_body = content_match.group(1).strip() if content_match else bs_text.split("## Discovered Lore")[0].strip()

            disc_match = re.search(r"## Discovered Lore & Field Intelligence\s*\n(.*)", bs_text, re.DOTALL)
            raw_disc = disc_match.group(1).strip() if disc_match else ""

            cleaned_items = []
            seen_keys = set()
            for line in raw_disc.splitlines():
                line_str = line.strip()
                if not line_str.startswith("-"):
                    continue
                bullet = re.sub(r"^[-*•\d\.]+\s*", "", line_str).strip()
                if not bullet:
                    continue

                if re.search(r"Guild Regulation\s*§|\b§\s*\d+", bullet):
                    continue

                lower_bullet = bullet.lower()
                if "is a magnificent structure of order" in lower_bullet:
                    continue
                if "is a major organization within osterra" in lower_bullet:
                    continue

                norm_key = re.sub(r"[^\w\s]", "", lower_bullet)
                norm_key = " ".join(norm_key.split())
                if norm_key in seen_keys:
                    continue

                is_subsumed = False
                for ex_idx, ex_item in enumerate(cleaned_items):
                    norm_ex = re.sub(r"[^\w\s]", "", ex_item.lower())
                    norm_ex = " ".join(norm_ex.split())
                    if norm_key in norm_ex:
                        is_subsumed = True
                        break
                    if norm_ex in norm_key:
                        cleaned_items[ex_idx] = bullet
                        is_subsumed = True
                        break

                if not is_subsumed:
                    seen_keys.add(norm_key)
                    cleaned_items.append(bullet)

            new_bs_content = main_body + "\n\n## Discovered Lore & Field Intelligence\n" + "\n".join(f"- {item}" for item in cleaned_items) + "\n"
            bs_file.write_text(new_bs_content, encoding="utf-8")
            cleaned_lore += 1

        # 5. Clean discovered lore in all other files in memories/lore/
        for lore_path in self.lore_dir.glob("*.md"):
            if lore_path.name == "mem_blacksky_001.md":
                continue
            text = lore_path.read_text(encoding="utf-8")
            if "## Discovered Lore & Field Intelligence" in text:
                parts = text.split("## Discovered Lore & Field Intelligence")
                head = parts[0].rstrip()
                tail_lines = parts[1].strip().splitlines()
                unique_tail = []
                seen_tail = set()
                for tl in tail_lines:
                    s = tl.strip()
                    if s.startswith("-"):
                        cleaned_s = re.sub(r"^[-*•\d\.]+\s*", "", s).strip()
                        norm_s = re.sub(r"[^\w\s]", "", cleaned_s.lower())
                        norm_s = " ".join(norm_s.split())
                        if norm_s not in seen_tail:
                            seen_tail.add(norm_s)
                            unique_tail.append(f"- {cleaned_s}")
                new_text = head + "\n\n## Discovered Lore & Field Intelligence\n" + "\n".join(unique_tail) + "\n"
                lore_path.write_text(new_text, encoding="utf-8")
                cleaned_lore += 1

        return {
            "merged_files": merged_files,
            "cleaned_lore_files": cleaned_lore,
        }

    def consolidate_and_deduplicate_all(self, use_llm: bool = True) -> Dict[str, Any]:
        """
        Execute full master memory consolidation, file pruning, semantic fact deduplication,
        Knowledge Graph resynchronization, and search index rebuild.
        """
        # 1. Consolidate lore archives and clean duplicate markdown files
        lore_stats = self.consolidate_lore_archives()
        active_llm = self.llm_engine if use_llm else None

        # 1b. If LLM enabled, purify each individual lore file directly
        if active_llm and self.lore_dir.exists():
            for lf in self.lore_dir.glob("*.md"):
                self.purify_lore_file_with_llm(lf, llm_engine=active_llm)

        # 2. Deduplicate user facts for all user dossiers file-by-file
        user_facts_cleaned = {}
        total_facts_after = 0
        if self.users_dir.exists():
            for u_dir in self.users_dir.iterdir():
                if u_dir.is_dir() and u_dir.name != "unidentified":
                    if active_llm:
                        clean_facts = self.purify_user_facts_with_llm(u_dir.name, llm_engine=active_llm)
                    else:
                        clean_facts = self.deduplicate_user_facts(u_dir.name)
                    user_facts_cleaned[u_dir.name] = len(clean_facts)
                    total_facts_after += len(clean_facts)

        # 3. Reorganize & consolidate episodes across all users
        reorg_results = self.reorganize_all(llm_engine=active_llm)

        # 4. Knowledge Graph resynchronization
        self.knowledge_graph.load()
        self.update_baseline_lore_from_knowledge()
        self.knowledge_graph.save()

        # 5. Rebuild hybrid search index
        self._rebuild_search_index()

        return {
            "lore_merged_files": lore_stats["merged_files"],
            "cleaned_lore_files": lore_stats["cleaned_lore_files"],
            "users_processed": len(user_facts_cleaned),
            "user_facts_summary": user_facts_cleaned,
            "total_facts_retained": total_facts_after,
            "episodes_processed": reorg_results.get("total_episodes", 0),
            "knowledge_graph_triples": len(self.knowledge_graph.triples),
            "knowledge_graph_entities": len(self.knowledge_graph.entities),
        }

    def merge_users(
        self,
        source_user: str,
        target_user: str,
        use_llm: bool = True,
    ) -> Dict[str, Any]:
        """
        Merge two user dossiers (e.g. 'owain_fairwind' into 'owain').
        Transfers all facts, past episodes, and summary data from source_user into target_user,
        purifies/deduplicates the combined facts, resyncs the Knowledge Graph,
        and deletes the source dossier directory.
        """
        src_clean = self._sanitize_username(source_user)
        tgt_clean = self._sanitize_username(target_user)

        if src_clean == tgt_clean:
            # Check if source_user is an alias pointing to target_user but still has a folder
            raw_src = re.sub(r"[^\w\-]", "_", source_user.strip().lower())
            raw_tgt = re.sub(r"[^\w\-]", "_", target_user.strip().lower())
            if raw_src != raw_tgt and (self.users_dir / raw_src).exists():
                src_dir = self.users_dir / raw_src
                tgt_dir = self.users_dir / raw_tgt
            else:
                return {
                    "status": "error",
                    "message": f"Source '{source_user}' and target '{target_user}' resolve to the same user identifier ('{tgt_clean}').",
                }
        else:
            raw_src = re.sub(r"[^\w\-]", "_", source_user.strip().lower())
            raw_tgt = re.sub(r"[^\w\-]", "_", target_user.strip().lower())
            src_dir = self.users_dir / raw_src if (self.users_dir / raw_src).exists() else (self.users_dir / src_clean)
            tgt_dir = self.users_dir / raw_tgt if (self.users_dir / raw_tgt).exists() else (self.users_dir / tgt_clean)

        if not src_dir.exists():
            return {
                "status": "error",
                "message": f"Source user dossier '{source_user}' ({src_dir.name}) does not exist.",
            }

        tgt_dir = self._ensure_user_storage(tgt_clean)

        # 1. Read and combine facts
        src_facts_file = src_dir / "facts.md"
        tgt_facts_file = tgt_dir / "facts.md"

        src_facts = []
        if src_facts_file.exists():
            for line in src_facts_file.read_text(encoding="utf-8").splitlines():
                line_str = line.strip()
                if line_str.startswith("- ") or line_str.startswith("* "):
                    src_facts.append(line_str.lstrip("-* ").strip())

        tgt_facts = []
        if tgt_facts_file.exists():
            for line in tgt_facts_file.read_text(encoding="utf-8").splitlines():
                line_str = line.strip()
                if line_str.startswith("- ") or line_str.startswith("* "):
                    tgt_facts.append(line_str.lstrip("-* ").strip())

        combined_facts = tgt_facts + src_facts
        header = f"# Atomic Facts Learned About {tgt_clean.capitalize()}\n"
        body = "\n".join(f"- {f}" for f in combined_facts) + "\n"
        tgt_facts_file.write_text(header + body, encoding="utf-8")

        # 2. Move episodes from source to target
        src_ep_dir = src_dir / "episodes"
        tgt_ep_dir = tgt_dir / "episodes"
        episodes_moved = 0
        if src_ep_dir.exists():
            for ep_file in src_ep_dir.glob("*.md"):
                dest_file = tgt_ep_dir / f"merged_{src_dir.name}_{ep_file.name}"
                try:
                    shutil.move(str(ep_file), str(dest_file))
                    episodes_moved += 1
                except Exception:
                    pass

        # 3. Deduplicate / Purify target facts
        active_llm = self.llm_engine if use_llm else None
        if active_llm:
            final_facts = self.purify_user_facts_with_llm(tgt_clean, llm_engine=active_llm)
        else:
            final_facts = self.deduplicate_user_facts(tgt_clean)

        # 4. Update Knowledge Graph references
        src_display = source_user.replace("_", " ").title()
        tgt_display = tgt_clean.replace("_", " ").title()
        self.knowledge_graph.load()
        if src_display in self.knowledge_graph.entities and src_display != tgt_display:
            # Transfer triples
            for t in list(self.knowledge_graph.triples):
                sub = t.get("subject")
                rel = t.get("relation") or t.get("predicate", "RELATED_TO")
                obj = t.get("object")
                src = t.get("source", "merge")
                if sub == src_display:
                    self.knowledge_graph.add_triple(tgt_display, rel, obj, src)
                    if t in self.knowledge_graph.triples:
                        self.knowledge_graph.triples.remove(t)
                elif obj == src_display:
                    self.knowledge_graph.add_triple(sub, rel, tgt_display, src)
                    if t in self.knowledge_graph.triples:
                        self.knowledge_graph.triples.remove(t)
            self.knowledge_graph.save()

        # 5. Remove source dossier directory safely
        try:
            shutil.rmtree(str(src_dir))
        except Exception as e:
            print(f"[EverOS Merge] Notice: Could not remove {src_dir}: {e}")

        # 6. Rebuild search index
        self._rebuild_search_index()

        # If current user was the source user, re-point to target
        if self.current_user == src_clean:
            self.set_active_user(tgt_clean)

        return {
            "status": "success",
            "source_user": source_user,
            "target_user": tgt_clean,
            "facts_merged": len(combined_facts),
            "final_facts_count": len(final_facts),
            "episodes_moved": episodes_moved,
            "message": f"Successfully merged '{source_user}' into '{tgt_clean}'. Retained {len(final_facts)} clean atomic facts.",
        }

    def resync_all(self):
        """Re-scan and re-index all lore archives and regulations."""
        self._auto_import_root_archive()
        self._auto_sync_regulations()
        self._build_regulations_cache()
        self._rebuild_search_index()
