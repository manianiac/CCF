#!/usr/bin/env python3
"""
Comprehensive EverOS History Distillation & Lore Migration Script.
Parses through ALL historical conversation episodes and summaries across every registered user,
leverages the local Gemma LLM (llama.cpp Metal GPU) to distill user personal facts,
and migrates all general world setting, faction, geographical, and historical lore directly
into the Master Realm Lore Archives in memories/lore/.
"""

import os
import re
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.llm_engine import LocalLLMEngine
from src.memory.memory_engine import EverOSMemoryEngine

console = Console()


def parse_dialogue_from_file(file_path: Path) -> List[str]:
    """Extract clean user and character dialogue lines from a markdown episode or summary."""
    if not file_path.exists():
        return []
    
    text = file_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    dialogue_lines = []
    
    for line in lines:
        line_str = line.strip()
        if line_str.startswith("**User**:") or line_str.startswith("**Character**:") or line_str.startswith("User:") or line_str.startswith("Character:"):
            dialogue_lines.append(line_str)
        elif line_str.startswith("### Session Turn") or line_str.startswith("## Context"):
            continue

    if not dialogue_lines and len(text.strip()) > 20:
        # Fallback for plain summaries or notes
        dialogue_lines = [l.strip() for l in lines if l.strip() and not l.strip().startswith("#")]

    return dialogue_lines


def process_user_history(
    user_name: str,
    user_dir: Path,
    llm: LocalLLMEngine,
    engine: EverOSMemoryEngine,
) -> Dict[str, Any]:
    """Process all historical episodes and summary for a single user dossier."""
    episodes_dir = user_dir / "episodes"
    summary_file = user_dir / "summary.md"
    
    all_episodes = sorted(episodes_dir.glob("*.md"), key=os.path.getmtime) if episodes_dir.exists() else []
    
    dialogue_turns = []
    # 1. Gather all episode dialogues
    for ep in all_episodes:
        turns = parse_dialogue_from_file(ep)
        if turns:
            dialogue_turns.append(f"--- [Episode: {ep.name}] ---\n" + "\n".join(turns))

    # 2. Gather existing summary if present
    if summary_file.exists():
        summary_turns = parse_dialogue_from_file(summary_file)
        if summary_turns:
            dialogue_turns.append("--- [Historical Summary] ---\n" + "\n".join(summary_turns))

    if not dialogue_turns:
        return {
            "user": user_name,
            "episodes_count": len(all_episodes),
            "status": "No historical dialogue found to process.",
            "user_facts_added": 0,
            "lore_updates_count": 0,
            "lore_updates": [],
        }

    full_dialogue = "\n\n".join(dialogue_turns)

    # 3. LLM Extraction Prompt
    system_prompt = """You are the Arcane Master Chronicler & Knowledge Architect for the fantasy realm of Osterra and the Guild of the Black Sky.
Your task is to analyze the complete conversation records and history of a mortal vessel interacting with Lil' Timmy (undead logistics coordinator).
You must thoroughly extract, distill, and partition ALL information into two distinct categories:

1. "user_facts": Facts specific ONLY to this mortal individual (e.g., character name, class/profession, personal gear, weapons, spells known, individual backstory, faction membership, private relationships, quirks).
2. "world_lore_updates": ALL general realm facts, world setting information, faction details/hierarchy, locations/cities (e.g. Haven, Confluence, Aspen's Rest), politics, magical regulations, artifacts, or history that belongs in the permanent Master Setting Archives (memories/lore/).

For each item in "world_lore_updates", specify:
- "topic": Name of the entity, faction, city, or concept (e.g. "The Grove", "Haven", "City of Confluence", "Kingdom of Eponore", "The White Ravens", "Magical Regulations").
- "target_file": Best matching target filename from existing lore:
  ["mem_blacksky_roster_leadership.md", "mem_factions_all_overview.md", "mem_faction_grove_001.md", "mem_faction_eponore_001.md", "mem_faction_whiteravens_001.md", "mem_faction_blackthorn_001.md", "mem_faction_cedarhill_001.md", "mem_faction_grimfrost_001.md", "mem_faction_khanate_001.md", "mem_faction_mellondor_001.md", "mem_faction_other_001.md", "mem_blacksky_001.md", "mem_blacksky_002.md", "mem_world_continents_001.md", "setting_black_sky_corporate.md", "setting_osterra_everwar.md"]
  (If no exact match exists, provide a clean descriptive filename e.g. "mem_location_haven.md").
- "fact": The exact, concise lore fact to permanently add to the realm archive.

Output ONLY a valid JSON object matching this schema (no markdown formatting, no other text):
{
  "narrative_summary": "Comprehensive 3-5 sentence narrative summary of this user's entire history and relationship with Timmy.",
  "user_facts": ["Fact 1", "Fact 2"],
  "world_lore_updates": [
    {
      "topic": "The Grove",
      "target_file": "mem_faction_grove_001.md",
      "fact": "Haven is a key settlement and haven for members of The Grove."
    }
  ]
}"""

    prompt_messages = [
        {
            "role": "user",
            "content": f"User Dossier Identifier: {user_name}\n\nComplete Historical Interaction Log:\n{full_dialogue[:12000]}",
        }
    ]

    try:
        raw_response = llm.generate_chat_response(
            system_prompt=system_prompt,
            messages=prompt_messages,
            max_tokens=4096,
        )

        cleaned = raw_response.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\n?", "", cleaned)
            cleaned = re.sub(r"\n?```$", "", cleaned)

        data = json.loads(cleaned)

        # Update summary.md
        if "narrative_summary" in data and data["narrative_summary"]:
            summary_content = f"""# Master Interaction Summary: {user_name.capitalize()}
- **Last Full Distillation**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
- **Total Historical Episodes Parsed**: {len(all_episodes)}

## Narrative Overview
{data['narrative_summary']}
"""
            (user_dir / "summary.md").write_text(summary_content, encoding="utf-8")

        # Update facts.md
        facts_added = 0
        for fact in data.get("user_facts", []):
            engine.add_user_fact(fact, user_name)
            facts_added += 1

        # Migrate world lore into memories/lore/
        transferred = []
        for update in data.get("world_lore_updates", []):
            topic = update.get("topic", "")
            target_file = update.get("target_file", "mem_factions_all_overview.md")
            lore_fact = update.get("fact", "")
            if lore_fact:
                engine.append_world_lore(target_file, topic, lore_fact)
                transferred.append(f"[{topic} -> {target_file}] {lore_fact}")

        return {
            "user": user_name,
            "episodes_count": len(all_episodes),
            "status": "Successfully distilled via LLM",
            "user_facts_added": facts_added,
            "lore_updates_count": len(transferred),
            "lore_updates": transferred,
        }

    except Exception as e:
        fallback_msg = engine.consolidate_user(user_name)
        return {
            "user": user_name,
            "episodes_count": len(all_episodes),
            "status": f"Fallback rule-based consolidation ({fallback_msg}) [LLM note: {e}]",
            "user_facts_added": 0,
            "lore_updates_count": 0,
            "lore_updates": [],
        }


def main():
    parser = argparse.ArgumentParser(
        description="Comprehensive historical episode parser and world lore distillation tool."
    )
    parser.add_argument(
        "--model",
        default="./models/llm/google_gemma-4-E2B-it-Q4_K_M.gguf",
        help="Path to GGUF model file",
    )
    parser.add_argument(
        "--user",
        type=str,
        help="Target a specific user only (default: all users in memories/users/)",
    )
    parser.add_argument(
        "--ctx",
        type=int,
        default=8192,
        help="Context window size for history parsing (default: 8192)",
    )

    args = parser.parse_args()

    console.print(Panel(
        "[bold cyan]💀 LIL' TIMMY ARCANUM: COMPREHENSIVE HISTORY DISTILLATION 💀[/bold cyan]\n"
        "[dim]Scanning all historical user episodes and distilling world lore into master memory...[/dim]",
        border_style="cyan"
    ))

    engine = EverOSMemoryEngine()
    users = [args.user] if args.user else engine.list_users()

    if not users:
        console.print("[bold yellow]No user profiles found in memories/users/.[/bold yellow]")
        return

    console.print(f"[bold green]✦ Initializing Local Gemma LLM Engine (Context: {args.ctx}, Metal GPU Accelerated)...[/bold green]")
    llm = LocalLLMEngine(
        model_path=args.model,
        n_ctx=args.ctx,
        n_gpu_layers=-1,
        temperature=0.3,
    )
    engine.set_llm_engine(llm)

    console.print(f"\n[bold magenta]Found {len(users)} user dossiers to analyze: {', '.join(users)}[/bold magenta]\n")

    results = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]Processing user interaction histories...", total=len(users))

        for u in users:
            u_dir = engine.users_dir / u
            if u_dir.is_dir():
                progress.update(task, description=f"[cyan]Distilling history for '[yellow]{u}[/yellow]'...")
                res = process_user_history(u, u_dir, llm, engine)
                results.append(res)
            progress.advance(task)

    # Sync baseline lore and regulations cache
    engine.update_baseline_lore_from_knowledge()
    engine._build_regulations_cache()

    # Results Table
    table = Table(title="Historical Distillation & Lore Migration Summary", border_style="green")
    table.add_column("User Dossier", style="bold white")
    table.add_column("Episodes", justify="center", style="yellow")
    table.add_column("User Facts", justify="center", style="cyan")
    table.add_column("World Lore Migrated", justify="center", style="green")
    table.add_column("Status", style="magenta")

    total_episodes = 0
    total_facts = 0
    total_lore = 0

    for r in results:
        table.add_row(
            r["user"],
            str(r["episodes_count"]),
            str(r["user_facts_added"]),
            str(r["lore_updates_count"]),
            r["status"][:45] + ("..." if len(r["status"]) > 45 else ""),
        )
        total_episodes += r["episodes_count"]
        total_facts += r["user_facts_added"]
        total_lore += r["lore_updates_count"]

    console.print("\n")
    console.print(table)

    # Detailed Lore Migration Report
    lore_transfers = [item for r in results for item in r.get("lore_updates", [])]
    if lore_transfers:
        console.print("\n[bold green]✦ Master World Lore Successfully Transferred to memories/lore/:[/bold green]")
        for item in lore_transfers:
            console.print(f"  [cyan]•[/cyan] {item}")

    console.print(f"\n[bold green]✓ Full History Distillation Complete![/bold green] Parsed [bold white]{total_episodes}[/bold white] episodes across [bold white]{len(users)}[/bold white] users. Added [bold cyan]{total_facts}[/bold cyan] user facts and [bold green]{total_lore}[/bold green] permanent world lore entries.\n")


if __name__ == "__main__":
    main()
