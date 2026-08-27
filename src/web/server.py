"""
Lil' Timmy Multi-User Web API & Application Server.
Provides isolated, per-client session management so concurrent users each have
their own independent conversation history, identity tracking, and state,
while sharing the local LLM model and EverOS long-term memory store.
"""

import os
import re
import json
import time
import uuid
import yaml
import urllib.parse
import threading
from http import HTTPStatus
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from typing import Dict, Any, Optional, List

from src.core.character import Character
from src.core.llm_engine import LocalLLMEngine
from src.memory.memory_engine import EverOSMemoryEngine

LLM_INFERENCE_LOCK = threading.Lock()


class ClientSession:
    """Represents an isolated user conversation session with its own Character state and Memory engine."""

    def __init__(
        self,
        session_id: str,
        character_config_path: str,
        system_config: Dict[str, Any],
        llm_engine: LocalLLMEngine,
        default_user: Optional[str] = None,
    ):
        self.session_id = session_id
        self.character = Character(character_config_path)
        self.system_config = system_config
        self.llm = llm_engine
        
        mem_cfg = self.system_config.get("memory", {})
        self.memory = EverOSMemoryEngine(
            store_dir=mem_cfg.get("store_dir", "./memories"),
            default_user=default_user,
            llm_engine=self.llm,
        )
        self.last_active = time.time()

    def process_turn(self, user_text: str, user_override: Optional[str] = None) -> Dict[str, Any]:
        """Process one conversational turn isolated to this client session."""
        self.last_active = time.time()
        clean_text = user_text.strip()

        # 1. Explicit Switch Command (e.g. /user toland, /switch elspeth, /login dane)
        if clean_text.startswith(("/user", "/switch", "/login", "/iam")):
            cmd_parts = clean_text.split(" ", 1)
            if len(cmd_parts) > 1 and cmd_parts[1].strip():
                new_user = self.memory._sanitize_username(cmd_parts[1].strip())
                self.memory.set_active_user(new_user)
                user_display = new_user.replace("_", " ").title()
                facts = self.memory.get_user_facts(new_user)
                known_note = f" I recall {len(facts)} entries in your dossier." if facts else " Registering a fresh traveler dossier in our ledgers."
                spoken = f"Welcome, esteemed {user_display}! Our arcane registers have been updated.{known_note} How may the Sacred Desk assist your journey in Confluence?"
                self.character.add_turn_to_history(user_text, spoken)
                return {
                    "session_id": self.session_id,
                    "user": new_user,
                    "thought": f"Switched active vessel to {new_user}.",
                    "emotion": "calculating",
                    "spoken": spoken,
                    "recalled_memories": [],
                    "character_mood": self.character.current_mood,
                }

        # 1b. Master Consolidation Command
        if clean_text.lower() in ("/consolidate_all", "/clean_memories", "/reorganize_all", "/consolidate"):
            results = self.memory.consolidate_and_deduplicate_all(use_llm=True)
            self.memory.log_consolidation_event(results, trigger="chat_slash_command")
            spoken = f"Master memory matrix consolidation complete! Deduplicated {results['users_processed']} user dossiers ({results['total_facts_retained']} unique facts retained) and pruned fragmented lore archives."
            self.character.add_turn_to_history(user_text, spoken)
            return {
                "session_id": self.session_id,
                "user": self.memory.current_user or "unidentified",
                "thought": "Executed master memory consolidation and deduplication across all user profiles and world archives.",
                "emotion": "proud",
                "spoken": spoken,
                "recalled_memories": [],
                "character_mood": "proud",
            }

        # 1c. Merge User Command (e.g. /merge owain_fairwind owain)
        if clean_text.startswith(("/merge_user", "/merge_users", "/merge")):
            parts = clean_text.split()
            if len(parts) >= 3:
                src_u = parts[1].strip()
                tgt_u = parts[2].strip()
                res = self.memory.merge_users(src_u, tgt_u, use_llm=True)
                spoken = f"Arcane rolls consolidated! {res.get('message')}"
                self.character.add_turn_to_history(user_text, spoken)
                return {
                    "session_id": self.session_id,
                    "user": self.memory.current_user or "unidentified",
                    "thought": f"Merged user dossier {src_u} into {tgt_u}.",
                    "emotion": "proud",
                    "spoken": spoken,
                    "recalled_memories": [],
                    "character_mood": "proud",
                }

        # 2. Identity Resolution
        if user_override and user_override != "unidentified":
            self.memory.set_active_user(user_override)
        elif not self.memory.current_user:
            self.memory.detect_and_set_user(clean_text)

        # 3. Require User Identification Before Answering Lore / Questions
        if not self.memory.current_user:
            rejection_spoken = (
                "Halt right there, anonymous vessel! Protocol 0.1 of the Sacred Desk strictly "
                "forbids dispensing intelligence, arcane ledgers, or realm lore to unidentified entities. "
                "Declare your name and identity first (or type /user <name>), so I may properly index your mortal vessel in our matrices!"
            )
            self.character.add_turn_to_history(user_text, rejection_spoken)
            return {
                "session_id": self.session_id,
                "user": "unidentified",
                "thought": "An unidentified mortal vessel is requesting data without introducing themselves. Protocol 0.1 strictly forbids answering questions for unregistered entities.",
                "emotion": "vigilant",
                "spoken": rejection_spoken,
                "recalled_memories": [],
                "character_mood": "vigilant",
            }

        # 4. Retrieve relevant memories for identified user
        mem_cfg = self.system_config.get("memory", {})
        top_k = int(mem_cfg.get("top_k_recall", 4))
        recalled = self.memory.retrieve_relevant_memories(user_text, top_k=top_k)
        recalled_texts = [m.content for m in recalled]
        user_profile = self.memory.get_user_profile()

        # 5. Build Prompt
        system_prompt = self.character.build_system_prompt(
            recalled_memories=recalled_texts,
            user_profile=user_profile,
        )

        current_messages = self.character.history + [{"role": "user", "content": user_text}]
        llm_cfg = self.system_config.get("llm", {})

        # 6. Thread-Safe LLM Generation across concurrent web requests
        with LLM_INFERENCE_LOCK:
            raw_output = self.llm.generate_chat_response(
                system_prompt=system_prompt,
                messages=current_messages,
                max_tokens=int(llm_cfg.get("max_tokens", 768)),
            )

        # 7. Parse Response & update session history
        resp = self.character.parse_response(raw_output)
        self.character.add_turn_to_history(user_text, resp.spoken)

        # 8. Save episode to EverOS
        self.memory.save_episode(
            user_message=user_text,
            character_response=resp.spoken,
            character_thought=resp.thought,
            emotion=resp.emotion,
        )

        return {
            "session_id": self.session_id,
            "user": self.memory.current_user or "unidentified",
            "thought": resp.thought,
            "emotion": resp.emotion,
            "spoken": resp.spoken,
            "recalled_memories": [m.to_dict() for m in recalled],
            "character_mood": self.character.current_mood,
        }


class SessionManager:
    """Manages active web client sessions and handles cleanup of expired sessions."""

    def __init__(
        self,
        character_config_path: str = "character.yaml",
        system_config_path: str = "config.yaml",
        default_user: Optional[str] = None,
    ):
        self.character_config_path = character_config_path
        self.system_config_path = system_config_path
        self.default_user = default_user

        # Load system config
        p = Path(system_config_path)
        with open(p, "r", encoding="utf-8") as f:
            self.system_config = yaml.safe_load(f)

        # Initialize shared LLM engine
        llm_cfg = self.system_config.get("llm", {})
        self.llm = LocalLLMEngine(
            model_path=llm_cfg.get("model_path", "./models/llm/google_gemma-4-26B-A4B-it-Q4_K_M.gguf"),
            n_ctx=int(llm_cfg.get("n_ctx", 8192)),
            n_gpu_layers=int(llm_cfg.get("n_gpu_layers", -1)),
            n_batch=int(llm_cfg.get("n_batch", 512)),
            n_ubatch=int(llm_cfg.get("n_ubatch", 256)),
            temperature=float(llm_cfg.get("temperature", 0.7)),
            flash_attn=bool(llm_cfg.get("flash_attn", False)),
        )

        # Global shared memory engine for stats/admin queries with periodic consolidation
        mem_cfg = self.system_config.get("memory", {})
        periodic_mins = int(mem_cfg.get("periodic_consolidation_minutes", 60))
        self.shared_memory = EverOSMemoryEngine(
            store_dir=mem_cfg.get("store_dir", "./memories"),
            llm_engine=self.llm,
            periodic_consolidation_minutes=periodic_mins,
        )

        self.sessions: Dict[str, ClientSession] = {}
        self.lock = threading.Lock()

    def get_or_create_session(self, session_id: Optional[str]) -> ClientSession:
        """Fetch an existing session or register a new one."""
        with self.lock:
            if not session_id or session_id not in self.sessions:
                new_id = session_id or str(uuid.uuid4())
                session = ClientSession(
                    session_id=new_id,
                    character_config_path=self.character_config_path,
                    system_config=self.system_config,
                    llm_engine=self.llm,
                    default_user=self.default_user,
                )
                self.sessions[new_id] = session
                return session
            
            return self.sessions[session_id]

    def cleanup_old_sessions(self, max_idle_sec: int = 7200):
        """Purge sessions inactive for more than 2 hours."""
        now = time.time()
        with self.lock:
            expired = [sid for sid, s in self.sessions.items() if now - s.last_active > max_idle_sec]
            for sid in expired:
                del self.sessions[sid]


class TimmyHTTPRequestHandler(SimpleHTTPRequestHandler):
    session_manager: Optional[SessionManager] = None
    static_dir: Path = Path(__file__).parent / "static"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(self.static_dir), **kwargs)

    def _send_json(self, data: Dict[str, Any], status: int = 200):
        body = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Session-ID")
        self.end_headers()
        self.wfile.write(body)

    def _get_session_id(self, payload: Optional[Dict] = None, params: Optional[Dict] = None) -> Optional[str]:
        if payload and payload.get("session_id"):
            return payload.get("session_id")
        if params and params.get("session_id"):
            return params.get("session_id")[0]
        header_sid = self.headers.get("X-Session-ID")
        if header_sid:
            return header_sid.strip()
        return None

    def do_OPTIONS(self):
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Session-ID")
        self.end_headers()

    def do_GET(self):
        try:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            params = urllib.parse.parse_qs(parsed.query)

            # 1. API: System Status & User Directory
            if path == "/api/status":
                sid = self._get_session_id(params=params)
                client_session = self.session_manager.get_or_create_session(sid)
                mem = client_session.memory

                users = mem.list_users()
                user_stats = []
                for u in users:
                    u_dir = mem.users_dir / u
                    ep_count = len(list((u_dir / "episodes").glob("*.md"))) if (u_dir / "episodes").exists() else 0
                    facts = mem.get_user_facts(u)
                    summary_exists = (u_dir / "summary.md").exists()
                    user_stats.append({
                        "id": u,
                        "name": u.capitalize(),
                        "episodes": ep_count,
                        "facts_count": len(facts),
                        "is_active": u == mem.current_user,
                        "has_summary": summary_exists,
                    })

                data = {
                    "character": {
                        "name": client_session.character.name,
                        "tagline": client_session.character.tagline,
                        "mood": client_session.character.current_mood,
                        "rapport": client_session.character.rapport_level,
                        "traits": client_session.character.traits,
                    },
                    "session_id": client_session.session_id,
                    "active_user": mem.current_user or "unidentified",
                    "registered_users": user_stats,
                    "lore_count": len(list(mem.lore_dir.glob("*.md"))),
                    "regulations_count": mem.count_regulations(),
                }
                self._send_json(data)
                return

            # 2. API: Search Regulations & Lore
            elif path == "/api/search":
                query = params.get("q", [""])[0].strip()
                if not query:
                    self._send_json({"results": []})
                    return

                memories = self.session_manager.shared_memory.retrieve_relevant_memories(query, top_k=8)
                results = [m.to_dict() for m in memories]
                self._send_json({"query": query, "results": results})
                return

            # Serve static web frontend
            return super().do_GET()

        except Exception as e:
            print(f"[CCF Web Server] Error handling GET {self.path}: {e}")
            self._send_json({"error": str(e), "status": 500}, status=500)

    def do_POST(self):
        try:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            # Read JSON body
            content_length = int(self.headers.get("Content-Length", 0))
            body_bytes = self.rfile.read(content_length) if content_length > 0 else b""
            payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}

            # 1. API: Process Chat Message Turn with Session Isolation
            if path == "/api/chat":
                message = payload.get("message", "").strip()
                user_override = payload.get("user", None)
                session_id = self._get_session_id(payload=payload)

                if not message:
                    self._send_json({"error": "Empty message"}, status=400)
                    return

                client_session = self.session_manager.get_or_create_session(session_id)
                result = client_session.process_turn(user_text=message, user_override=user_override)
                self._send_json(result)
                return

            # 2. API: Switch / Set Active User for this session
            elif path == "/api/user/switch":
                new_user = payload.get("user", None)
                session_id = self._get_session_id(payload=payload)
                client_session = self.session_manager.get_or_create_session(session_id)

                if new_user and new_user != "unidentified":
                    client_session.memory.set_active_user(new_user)
                else:
                    client_session.memory.set_active_user(None)
                
                self._send_json({
                    "session_id": client_session.session_id,
                    "active_user": client_session.memory.current_user or "unidentified",
                    "status": "success",
                })
                return

            # 3. API: Reset Session Dialogue Context
            elif path == "/api/clear_chat":
                session_id = self._get_session_id(payload=payload)
                client_session = self.session_manager.get_or_create_session(session_id)
                client_session.character.history.clear()
                self._send_json({"status": "success", "session_id": client_session.session_id, "message": "Chat history cleared"})
                return

            # 4. API: Admin On-Demand Master Memory Consolidation
            elif path == "/api/admin/consolidate":
                res = self.session_manager.shared_memory.consolidate_and_deduplicate_all(use_llm=True)
                self.session_manager.shared_memory.log_consolidation_event(res, trigger="admin_api")
                self._send_json({"status": "success", "results": res})
                return

            # 5. API: Merge Two User Profiles
            elif path == "/api/admin/merge_users":
                src = payload.get("source_user", "").strip()
                tgt = payload.get("target_user", "").strip()
                if not src or not tgt:
                    self._send_json({"status": "error", "message": "Missing 'source_user' or 'target_user'"}, status=400)
                    return
                res = self.session_manager.shared_memory.merge_users(src, tgt, use_llm=True)
                self._send_json(res)
                return

            self._send_json({"error": "Not Found"}, status=404)

        except Exception as e:
            print(f"[CCF Web Server] Error handling POST {self.path}: {e}")
            self._send_json({
                "error": str(e),
                "spoken": f"Arcane disruption detected at the Sacred Desk: {e}",
                "emotion": "concerned",
            }, status=500)


def get_local_ip_addresses() -> List[str]:
    """Retrieve local LAN IP addresses for display."""
    ips = []
    try:
        import socket
        hostname = socket.gethostname()
        for ip in socket.gethostbyname_ex(hostname)[2]:
            if not ip.startswith("127."):
                ips.append(ip)
    except Exception:
        pass
    return ips


def run_web_server(
    host: str = "0.0.0.0",
    port: int = 8080,
    character_config: str = "character.yaml",
    system_config: str = "config.yaml",
    default_user: Optional[str] = None,
):
    """Initialize session manager and start multi-client HTTP server."""
    manager = SessionManager(
        character_config_path=character_config,
        system_config_path=system_config,
        default_user=default_user,
    )
    TimmyHTTPRequestHandler.session_manager = manager

    server_address = (host, port)
    httpd = HTTPServer(server_address, TimmyHTTPRequestHandler)
    local_ips = get_local_ip_addresses()

    print(f"\n==================================================================")
    print(f"✦ Lil' Timmy Telepathic Nexus (Multi-Session Enabled) Running!")
    print(f"✦ Local Access:   http://localhost:{port}")
    if local_ips:
        for ip in local_ips:
            print(f"✦ Network Access: http://{ip}:{port}")
    else:
        print(f"✦ Network Access: http://0.0.0.0:{port}")
    try:
        httpd.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        print("\n[Web Server] Shutting down gracefully...")
        try:
            httpd.server_close()
        except Exception:
            pass
        if hasattr(manager, "llm") and manager.llm:
            try:
                manager.llm.llm = None
            except Exception:
                pass
