#!/usr/bin/env python3
"""
Memory Reorganization & Consolidation Script.
Manages user profiles, organizes episodes by user, cleans legacy test logs,
and consolidates past episodes into structured summaries.
"""

import sys
import argparse
from pathlib import Path
from rich.console import Console
from rich.table import Table

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.memory.memory_engine import EverOSMemoryEngine

console = Console()


def show_memory_status(engine: EverOSMemoryEngine):
    console.print("\n[bold cyan]=== EverOS Memory Store Status ===[/bold cyan]\n")

    # 1. Lore & Regulations Archive
    lore_files = list(engine.lore_dir.glob("*.md"))
    console.print(f"[bold magenta]• Global Realm Lore Archives:[/bold magenta] {len(lore_files)} files in [dim]memories/lore/[/dim]")
    console.print(f"[bold yellow]• Guild Magical Regulations Indexed:[/bold yellow] {engine.count_regulations()} sections across 32 Parts in [dim]memories/regulations/[/dim]\n")

    # 2. Users Table
    users = engine.list_users()
    table = Table(title="Registered User Profiles (memories/users/)", border_style="cyan")
    table.add_column("User Identifier", style="bold white")
    table.add_column("Episodes", justify="center", style="yellow")
    table.add_column("Facts Learned", justify="center", style="green")
    table.add_column("Summary Status", style="magenta")

    if users:
        for u in users:
            u_dir = engine.users_dir / u
            ep_count = len(list((u_dir / "episodes").glob("*.md"))) if (u_dir / "episodes").exists() else 0
            facts = engine.get_user_facts(u)
            has_summary = "Consolidated" if (u_dir / "summary.md").exists() else "Pending"
            table.add_row(u, str(ep_count), str(len(facts)), has_summary)
    else:
        table.add_row("[dim]None registered yet[/dim]", "0", "0", "-")

    console.print(table)


def main():
    parser = argparse.ArgumentParser(
        description="Reorganize and consolidate EverOS user memories and lore."
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Display summary status of all user memories and lore files",
    )
    parser.add_argument(
        "--clean-episodes",
        action="store_true",
        help="Clean up test conversation episodes from memories",
    )
    parser.add_argument(
        "--consolidate",
        "--reorganize",
        action="store_true",
        dest="consolidate",
        help="Consolidate past conversation episodes, deduplicate facts, and update baseline lore",
    )
    parser.add_argument(
        "--user",
        type=str,
        help="Target a specific user for consolidation or profile setup",
    )
    parser.add_argument(
        "--create-user",
        type=str,
        help="Initialize a new user profile (e.g. --create-user elspeth)",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Use local Gemma LLM to intelligently distill user facts and transfer world lore to main memory",
    )

    args = parser.parse_args()

    llm = None
    if args.use_llm and args.consolidate:
        from src.core.llm_engine import LocalLLMEngine
        with console.status("[cyan]Loading local Gemma LLM for memory synthesis...[/cyan]"):
            llm = LocalLLMEngine(
                model_path="./models/llm/google_gemma-4-E2B-it-Q4_K_M.gguf",
                n_ctx=4096,
                n_gpu_layers=-1,
            )

    engine = EverOSMemoryEngine(llm_engine=llm)

    if args.clean_episodes:
        engine.clean_all_episodes()
        console.print("[bold green]✓ Successfully cleaned up past test conversation episodes.[/bold green]")

    if args.create_user:
        u_dir = engine._ensure_user_storage(args.create_user)
        console.print(f"[bold green]✓ Created user storage for '{args.create_user}':[/bold green] [dim]{u_dir}[/dim]")

    if args.consolidate:
        if args.user:
            if llm:
                distill_res = engine.llm_distill_and_reorganize_user(args.user, llm)
                console.print(f"[green]• {distill_res['status']}[/green]")
            else:
                result = engine.consolidate_user(args.user)
                console.print(f"[green]• {result}[/green]")
        else:
            report = engine.reorganize_all(llm_engine=llm)
            console.print(f"[bold green]✓ Memory Reorganization & Baseline Lore Sync Complete![/bold green]")
            console.print(f"[cyan]• Processed {report['users_processed']} user dossiers ({report['total_episodes']} total episodes)[/cyan]")
            for u, details in report["user_details"].items():
                console.print(f"  - [white]{u}[/white]: {details['status']}")

    if args.status or not (args.clean_episodes or args.consolidate or args.create_user):
        show_memory_status(engine)


if __name__ == "__main__":
    main()
