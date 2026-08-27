"""
AI Character + EverOS Persistent Memory Session (Zero Voice Dependencies).
Dedicated module for testing, debugging, and interacting with character cognition,
multi-user memory isolation, and dynamic identity recognition.
"""

import os
import re
from pathlib import Path
from typing import Optional, List, Dict, Any
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from src.memory.memory_engine import EverOSMemoryEngine
from src.core.character import Character, CharacterResponse
from src.core.llm_engine import LocalLLMEngine
from src.ui.terminal_view import TerminalView

console = Console()


class AIMemorySession:
    def __init__(
        self,
        character_config_path: str = "character.yaml",
        system_config_path: str = "config.yaml",
        default_user: Optional[str] = None,
    ):
        self.character = Character(character_config_path)
        self.system_config = self._load_system_config(system_config_path)
        self.view = TerminalView(self.character.name)

        # 1. Initialize EverOS Memory Engine with optional default user (starts unknown if None)
        mem_cfg = self.system_config.get("memory", {})
        self.memory = EverOSMemoryEngine(
            store_dir=mem_cfg.get("store_dir", "./memories"),
            default_user=default_user,
        )

        # 2. Initialize Local LLM Engine (configured for 16GB dedicated memory budget)
        self.llm_cfg = self.system_config.get("llm", {})
        self.llm = LocalLLMEngine(
            model_path=self.llm_cfg.get("model_path", "./models/llm/google_gemma-4-E2B-it-Q4_K_M.gguf"),
            n_ctx=int(self.llm_cfg.get("n_ctx", 16384)),
            n_gpu_layers=int(self.llm_cfg.get("n_gpu_layers", -1)),
            n_batch=int(self.llm_cfg.get("n_batch", 1024)),
            n_ubatch=int(self.llm_cfg.get("n_ubatch", 512)),
            temperature=float(self.llm_cfg.get("temperature", 0.7)),
        )
        self.memory.set_llm_engine(self.llm)

    def _load_system_config(self, path_str: str) -> Dict[str, Any]:
        p = Path(path_str)
        if not p.exists():
            return {}
        with open(p, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def process_turn(self, user_text: str) -> CharacterResponse:
        """Process one complete conversation turn with user identity detection, memory recall, and episode logging."""
        clean_text = user_text.strip()

        # 1. Handle Explicit Switch Commands (/user <name>, /switch <name>)
        if clean_text.startswith(("/user", "/switch", "/login", "/iam")):
            cmd_parts = clean_text.split(" ", 1)
            if len(cmd_parts) > 1 and cmd_parts[1].strip():
                new_user = self.memory._sanitize_username(cmd_parts[1].strip())
                self.memory.set_active_user(new_user)
                user_display = new_user.replace("_", " ").title()
                facts = self.memory.get_user_facts(new_user)
                known_note = f" I recall {len(facts)} entries in your dossier." if facts else " Registering a fresh mortal dossier in our ledgers."
                spoken = f"Identity verified! Telepathic matrices re-keyed to meat-sack profile '{user_display}'.{known_note} How may the Sacred Desk serve your logistical ambitions?"
                parsed = CharacterResponse(spoken=spoken, thought=f"Switched active vessel to {new_user}.", emotion="calculating")
                self.view.print_character_turn(spoken=parsed.spoken, thought=parsed.thought, emotion=parsed.emotion)
                self.character.add_turn_to_history(user_text, parsed.spoken)
                return parsed

        # 2. Check if user introduces themselves
        if not self.memory.current_user:
            detected = self.memory.detect_and_set_user(clean_text)
            if detected:
                console.print(f"[bold green]✦ Identity Recognized: Linked to meat-sack profile '[cyan]{detected}[/cyan]'[/bold green]")

        # 3. Display user input
        active_label = f"You ({self.memory.current_user.capitalize()})" if self.memory.current_user else "You (Unidentified Meat-Sack)"
        panel = Panel(
            Text(user_text, style="bold white"),
            title=f"[bold green]{active_label}[/bold green]",
            border_style="green",
            padding=(0, 1),
        )
        console.print(panel)

        # 4. Require User Identification Before Answering Lore / Questions
        if not self.memory.current_user:
            rejection_spoken = (
                "Halt right there, anonymous vessel! Protocol 0.1 of the Sacred Desk strictly "
                "forbids dispensing intelligence, arcane ledgers, or realm lore to unidentified entities. "
                "Declare your name and identity first (or type /user <name>), so I may properly index your mortal vessel in our matrices!"
            )
            parsed = CharacterResponse(
                spoken=rejection_spoken,
                thought="An unidentified mortal vessel is requesting data without introducing themselves. Protocol 0.1 strictly forbids answering questions for unregistered entities.",
                emotion="vigilant",
            )
            self.view.print_character_turn(spoken=parsed.spoken, thought=parsed.thought, emotion=parsed.emotion)
            self.character.add_turn_to_history(user_text, parsed.spoken)
            return parsed

        # 5. Retrieve relevant EverOS memories for identified user
        recalled = self.memory.retrieve_relevant_memories(user_text, top_k=3)
        recalled_texts = [m.content for m in recalled]
        user_profile = self.memory.get_user_profile()

        # 6. Build structured system prompt
        system_prompt = self.character.build_system_prompt(
            recalled_memories=recalled_texts,
            user_profile=user_profile,
        )

        # 5. Construct messages payload
        current_messages = self.character.history + [{"role": "user", "content": user_text}]

        self.view.print_status("Timmy calculating & scanning arcane ledgers...", style="magenta")

        # 6. Local LLM inference
        raw_output = self.llm.generate_chat_response(
            system_prompt=system_prompt,
            messages=current_messages,
            max_tokens=int(self.llm_cfg.get("max_tokens", 512)),
        )

        # 7. Parse multi-aspect response
        parsed: CharacterResponse = self.character.parse_response(raw_output)

        # 8. Render rich character response card
        self.view.print_character_turn(
            spoken=parsed.spoken,
            thought=parsed.thought,
            emotion=parsed.emotion,
            recalled_memories=recalled_texts if recalled_texts else None,
        )

        # 9. Append to session history
        self.character.add_turn_to_history(user_text, parsed.spoken)

        # 10. Consolidate to EverOS episodic memory
        ep_path = self.memory.save_episode(
            user_message=user_text,
            character_response=parsed.spoken,
            character_thought=parsed.thought,
            emotion=parsed.emotion,
        )
        target_name = self.memory.current_user or "unidentified"
        self.view.print_status(f"Saved episode to EverOS: [dim]{target_name}/{ep_path.name}[/dim]", style="green")

        return parsed

    def show_memories(self):
        """Display all stored lore archive entries, active user facts, and recent episodes."""
        active_user = self.memory.current_user or "unidentified"

        # 1. Show Lore Archive
        lore_files = sorted(self.memory.lore_dir.glob("*.md"))
        lore_table = Table(title="[bold magenta]EverOS Realm Lore Archive (memories/lore/)[/bold magenta]", border_style="magenta")
        lore_table.add_column("ID", justify="right", style="cyan", no_wrap=True)
        lore_table.add_column("Topic Title", style="bold white")
        lore_table.add_column("Category", style="yellow")
        lore_table.add_column("Tags", style="dim white")

        for lf in lore_files:
            text = lf.read_text(encoding="utf-8")
            title_line = text.splitlines()[0] if text.splitlines() else lf.stem
            title = title_line.lstrip("# ").strip()
            cat_match = re.search(r"\*\*Category\*\*:\s*(.*)", text)
            category = cat_match.group(1).strip() if cat_match else "General"
            tags_match = re.search(r"\*\*Tags\*\*:\s*(.*)", text)
            tags = tags_match.group(1).strip() if tags_match else ""
            lore_table.add_row(lf.stem, title, category, tags[:40] + ("..." if len(tags) > 40 else ""))

        console.print(lore_table)

        # 2. Show Active User Facts
        facts = self.memory.get_user_facts(active_user)
        table = Table(title=f"[bold yellow]Civic Records & Facts for '{active_user.capitalize()}'[/bold yellow]", border_style="yellow")
        table.add_column("#", justify="right", style="cyan", no_wrap=True)
        table.add_column("Fact Content", style="white")

        if facts:
            for idx, f in enumerate(facts, 1):
                table.add_row(str(idx), f)
        else:
            table.add_row("-", f"No specific facts stored for '{active_user}' yet.")
        console.print(table)

        # 3. Show recent episodes for active user
        user_episodes_dir = self.memory.users_dir / active_user / "episodes"
        if user_episodes_dir.exists():
            episodes = sorted(user_episodes_dir.glob("episode_*.md"), key=os.path.getmtime, reverse=True)
            ep_table = Table(title=f"[bold cyan]Recent Episodes for '{active_user.capitalize()}'[/bold cyan]", border_style="cyan")
            ep_table.add_column("Filename", style="cyan")
            ep_table.add_column("Snippet", style="white")

            for ep in episodes[:5]:
                snippet = self.memory._extract_dialogue_snippet(ep.read_text(encoding="utf-8"))
                ep_table.add_row(ep.name, snippet[:80] + ("..." if len(snippet) > 80 else ""))
            console.print(ep_table)

    def show_users(self):
        """Display all registered meat-sack profiles."""
        users = self.memory.list_users()
        table = Table(title="[bold cyan]Registered Meat-Sacks (memories/users/)[/bold cyan]", border_style="cyan")
        table.add_column("User Identifier", style="bold white")
        table.add_column("Episodes", justify="center", style="yellow")
        table.add_column("Facts Learned", justify="center", style="green")
        table.add_column("Active", justify="center", style="magenta")

        if users:
            for u in users:
                u_dir = self.memory.users_dir / u
                ep_count = len(list((u_dir / "episodes").glob("*.md"))) if (u_dir / "episodes").exists() else 0
                facts = self.memory.get_user_facts(u)
                is_active = "● Current" if u == self.memory.current_user else ""
                table.add_row(u, str(ep_count), str(len(facts)), is_active)
        else:
            table.add_row("None registered yet", "0", "0", "")
        console.print(table)

    def show_memory_status(self):
        """Display comprehensive overview of lore archives, regulations, and users."""
        lore_count = len(list(self.memory.lore_dir.glob("*.md")))
        reg_count = self.memory.count_regulations()
        console.print(f"\n[bold magenta]• Global Setting Lore Archives:[/bold magenta] {lore_count} files in [dim]memories/lore/[/dim]")
        console.print(f"[bold yellow]• Guild Magical Regulations:[/bold yellow] {reg_count} sections in [dim]memories/regulations/[/dim]\n")
        self.show_users()

    def show_aspects(self):
        """Display current character multi-aspect state."""
        active_user = self.memory.current_user or "Unidentified Meat-Sack"
        panel = Panel(
            Text.from_markup(
                f"[bold cyan]Name:[/bold cyan] {self.character.name}\n"
                f"[bold cyan]Tagline:[/bold cyan] {self.character.tagline}\n"
                f"[bold cyan]Active Speaker:[/bold cyan] [bold yellow]{active_user.capitalize()}[/bold yellow]\n"
                f"[bold cyan]Current Mood/Emotion:[/bold cyan] [bold magenta]{self.character.current_mood}[/bold magenta]\n"
                f"[bold cyan]Rapport Level:[/bold cyan] [bold yellow]{self.character.rapport_level}/10[/bold yellow]\n"
                f"[bold cyan]Traits:[/bold cyan] {', '.join(self.character.traits[:3])}...\n"
                f"[bold cyan]Active Session Turns:[/bold cyan] {len(self.character.history) // 2}"
            ),
            title="[bold magenta]Character Multi-Aspect State[/bold magenta]",
            border_style="magenta",
        )
        console.print(panel)

    def show_profile(self):
        """Display the persistent user profile."""
        profile = self.memory.get_user_profile()
        panel = Panel(
            Text(profile, style="white"),
            title=f"[bold yellow]Profile ({self.memory.current_user or 'Unidentified'})[/bold yellow]",
            border_style="yellow",
        )
        console.print(panel)

    def start_interactive_loop(self):
        """Interactive REPL specifically for testing AI and User-Centric Memory."""
        banner_text = Text()
        banner_text.append(f"✦ {self.character.name.upper()} ✦", style="bold cyan")
        banner_text.append(" — EverOS Multi-User Memory Mode\n\n", style="italic white")
        banner_text.append("• Active Speaker: ", style="dim")
        active_display = self.memory.current_user.capitalize() if self.memory.current_user else "[Unidentified Mortal Vessel]"
        banner_text.append(f"{active_display}\n", style="bold yellow")
        banner_text.append("• Model: ", style="dim")
        banner_text.append("Google Gemma 4 E2B-it (Metal GPU accelerated)\n", style="bold green")
        banner_text.append("• Commands: ", style="dim")
        banner_text.append("/reorganize, /clean_episodes, /status, /user <name>, /users, /memories, /profile, /help\n", style="bold magenta")

        panel = Panel(
            banner_text,
            title="[bold blue]AI + User-Centric Memory Testbed[/bold blue]",
            border_style="cyan",
            padding=(1, 2),
        )
        console.print(panel)
        console.print("[dim]Type your message or a command and press Enter (Timmy starts not knowing who you are unless you introduce yourself):[/dim]\n")

        while True:
            try:
                user_label = self.memory.current_user.capitalize() if self.memory.current_user else "You"
                user_input = input(f"{user_label} > ").strip()
                if not user_input:
                    continue

                if user_input.lower() in ("exit", "quit", "/exit", "/quit"):
                    console.print("[dim]Exiting session. May your desk remain untouched.[/dim]")
                    break

                # Commands
                if user_input.startswith("/"):
                    cmd_parts = user_input.split(" ", 1)
                    cmd = cmd_parts[0].lower()
                    arg = cmd_parts[1].strip() if len(cmd_parts) > 1 else ""

                    if cmd in ("/user", "/switch", "/login"):
                        if arg:
                            self.memory.set_active_user(arg)
                            console.print(f"[bold green]✓ Active speaker set to:[/bold green] [cyan]{arg.capitalize()}[/cyan]")
                        else:
                            self.memory.set_active_user(None)
                            console.print("[yellow]Switched to unidentified mortal vessel state.[/yellow]")
                    elif cmd in ("/users", "/list_users"):
                        self.show_users()
                    elif cmd in ("/whoami", "/current_user"):
                        curr = self.memory.current_user.capitalize() if self.memory.current_user else "Unidentified Mortal Vessel"
                        console.print(f"[bold cyan]Current Active Speaker:[/bold cyan] [yellow]{curr}[/yellow]")
                    elif cmd in ("/reorganize", "/reorg", "/consolidate_all", "/clean_memories"):
                        console.print("[cyan]Executing master memory consolidation, fact deduplication, and file pruning...[/cyan]")
                        results = self.memory.consolidate_and_deduplicate_all(use_llm=True)
                        console.print(
                            f"[bold green]✓ Master consolidation complete![/bold green] "
                            f"Cleaned {results['users_processed']} user dossiers ({results['total_facts_retained']} unique facts retained), "
                            f"deduplicated {results['cleaned_lore_files']} lore files."
                        )
                        self.show_users()
                    elif cmd in ("/clean_episodes", "/purge_episodes", "/clear_episodes"):
                        self.memory.clean_all_episodes()
                        console.print("[bold green]✓ Cleaned up all past conversation episode logs (facts and profiles preserved).[/bold green]")
                    elif cmd in ("/resync", "/reload_lore"):
                        self.memory.resync_all()
                        console.print(f"[bold green]✓ Re-indexed lore archives and {self.memory.count_regulations()} Guild regulations.[/bold green]")
                    elif cmd in ("/status", "/mem_status"):
                        self.show_memory_status()
                    elif cmd in ("/memories", "/memory", "/facts"):
                        self.show_memories()
                    elif cmd in ("/profile", "/who"):
                        self.show_profile()
                    elif cmd in ("/aspects", "/mood"):
                        self.show_aspects()
                    elif cmd == "/consolidate":
                        user_to_cons = self.memory.current_user
                        if user_to_cons:
                            res = self.memory.consolidate_user(user_to_cons)
                            console.print(f"[green]✓ {res}[/green]")
                        else:
                            console.print("[yellow]Cannot consolidate for unidentified user. Switch to a user first (/user <name>) or use /reorganize to consolidate all.[/yellow]")
                    elif cmd in ("/merge_user", "/merge_users", "/merge"):
                        if arg and len(arg.split()) >= 2:
                            parts = arg.split()
                            src_u = parts[0].strip()
                            tgt_u = parts[1].strip()
                            console.print(f"[cyan]Merging user dossier '[yellow]{src_u}[/yellow]' into '[green]{tgt_u}[/green]'...[/cyan]")
                            res = self.memory.merge_users(src_u, tgt_u, use_llm=True)
                            if res.get("status") == "success":
                                console.print(f"[bold green]✓ {res.get('message')}[/bold green]")
                                self.show_users()
                            else:
                                console.print(f"[bold red]✗ Merge Error:[/bold red] {res.get('message')}")
                        else:
                            console.print("[yellow]Usage: /merge_user <source_user> <target_user> (e.g. /merge_user owain_fairwind owain)[/yellow]")
                    elif cmd == "/add_fact":
                        if arg:
                            self.memory.add_user_fact(arg)
                            console.print(f"[green]✓ Added fact for {self.memory.current_user or 'unidentified'}:[/green] {arg}")
                        else:
                            console.print("[yellow]Usage: /add_fact <fact text>[/yellow]")
                    elif cmd == "/set_mood":
                        if arg:
                            self.character.current_mood = arg
                            console.print(f"[green]✓ Character mood set to:[/green] [magenta]{arg}[/magenta]")
                        else:
                            console.print("[yellow]Usage: /set_mood <mood description>[/yellow]")
                    elif cmd in ("/clear", "/reset"):
                        self.character.history.clear()
                        console.print("[green]✓ Session dialogue history cleared. (Long-term memories preserved).[/green]")
                    elif cmd == "/help":
                        console.print(
                            "[bold cyan]Available Commands:[/bold cyan]\n"
                            "  /reorganize       - Consolidate and reorganize all user profiles & memory matrices\n"
                            "  /clean_episodes   - Clean up past episode logs across all users\n"
                            "  /status           - Display full EverOS memory status & registered users\n"
                            "  /resync           - Re-index setting lore archives & Guild regulations\n"
                            "  /user <name>      - Switch or set active user profile (e.g. /user toland)\n"
                            "  /users            - List all registered user profiles and memory counts\n"
                            "  /whoami           - Show current identified speaker\n"
                            "  /memories         - Show lore archive, user facts, and recent episodes\n"
                            "  /profile          - View active user profile\n"
                            "  /consolidate      - Consolidate active user's episodes into summary\n"
                            "  /aspects          - Show character mood, traits, and rapport\n"
                            "  /add_fact <text>  - Manually add a learned fact for active user\n"
                            "  /set_mood <mood>  - Update character's emotional tone\n"
                            "  /clear            - Clear active session history\n"
                            "  exit              - Quit the session\n"
                        )
                    else:
                        console.print(f"[yellow]Unknown command '{cmd}'. Type /help for options.[/yellow]")
                    continue

                self.process_turn(user_input)
                print()

            except (KeyboardInterrupt, EOFError):
                console.print("\n[dim]Session closed.[/dim]")
                break
            finally:
                pass

        self.close()

    def close(self):
        """Cleanly close all memory and LLM resources."""
        if hasattr(self, "memory") and self.memory is not None:
            try:
                with self.memory._timer_lock:
                    if self.memory._consolidation_timer:
                        self.memory._consolidation_timer.cancel()
            except Exception:
                pass
        if hasattr(self, "llm") and self.llm is not None:
            try:
                self.llm.close()
            except Exception:
                pass
