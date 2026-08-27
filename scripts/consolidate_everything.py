#!/usr/bin/env python3
"""
Master Memory Consolidation & Semantic Deduplication Tool.
Performs holistic multi-user and world-lore deduplication, file pruning,
Knowledge Graph resynchronization, and hybrid search index rebuilding.
"""

import sys
import argparse
import yaml
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# Add CCF root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.memory.memory_engine import EverOSMemoryEngine
from src.core.llm_engine import LocalLLMEngine

console = Console()


def load_config(config_path: Path) -> dict:
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def main():
    parser = argparse.ArgumentParser(
        description="Master Memory Consolidation & Deduplication Tool for Lil' Timmy."
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to system configuration YAML (default: config.yaml)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Run fast rule-based deduplication without loading LLM into memory",
    )
    parser.add_argument(
        "--clean-episodes",
        action="store_true",
        help="Purge past raw conversation episode markdown files after consolidating facts",
    )

    args = parser.parse_args()
    config = load_config(Path(args.config))
    mem_cfg = config.get("memory", {})
    llm_cfg = config.get("llm", {})

    console.print(
        Panel.fit(
            "[bold cyan]💀 LIL' TIMMY ARCANUM: MASTER MEMORY CONSOLIDATION & DEDUPLICATION 💀[/bold cyan]\n"
            "[dim]Cleaning redundant facts, pruning fragmented lore files, and resynchronizing Knowledge Graph...[/dim]",
            border_style="cyan",
        )
    )

    llm_engine = None
    if not args.no_llm:
        model_path = llm_cfg.get("model_path", "./models/llm/google_gemma-4-E2B-it-Q4_K_M.gguf")
        if Path(model_path).exists():
            console.print("[cyan]✦ Initializing Local Gemma LLM Engine for Deep Memory Synthesis...[/cyan]")
            try:
                llm_engine = LocalLLMEngine(
                    model_path=model_path,
                    n_ctx=8192,
                    n_gpu_layers=int(llm_cfg.get("n_gpu_layers", -1)),
                    temperature=0.3,
                    max_tokens=4096,
                )
            except Exception as e:
                console.print(f"[yellow]Could not initialize LLM: {e}. Falling back to rule-based deduplication.[/yellow]")

    memory_engine = EverOSMemoryEngine(
        store_dir=mem_cfg.get("store_dir", "./memories"),
        llm_engine=llm_engine,
    )

    console.print("\n[bold green]✦ Executing Master Memory Consolidation & Deduplication...[/bold green]")
    results = memory_engine.consolidate_and_deduplicate_all(use_llm=bool(llm_engine))
    memory_engine.log_consolidation_event(results, trigger="cli_manual")

    if args.clean_episodes:
        memory_engine.clean_all_episodes()
        console.print("[bold green]✓ Purged raw conversation episode logs across all dossiers.[/bold green]")

    # Print summary table
    table = Table(
        title="Master Consolidation & Clean-Up Summary",
        header_style="bold magenta",
        border_style="cyan",
    )
    table.add_column("Category", style="cyan")
    table.add_column("Details", style="white")

    if results["lore_merged_files"]:
        table.add_row("Merged / Pruned Lore Files", "\n".join(f"• {m}" for m in results["lore_merged_files"]))
    else:
        table.add_row("Merged / Pruned Lore Files", "All lore files are already in canonical state.")

    table.add_row("Cleaned Lore Files", f"{results['cleaned_lore_files']} master lore files deduplicated")
    table.add_row("User Dossiers Cleaned", f"{results['users_processed']} user dossiers")

    user_facts_detail = []
    for u, count in results["user_facts_summary"].items():
        user_facts_detail.append(f"{u.capitalize()}: {count} unique facts retained")
    table.add_row("User Facts Retained", "\n".join(user_facts_detail))

    table.add_row("Knowledge Graph Status", f"{results['knowledge_graph_entities']} entities, {results['knowledge_graph_triples']} directional triples")

    console.print(table)
    console.print(f"\n[bold green]✓ Master Memory Consolidation Complete![/bold green] All files deduplicated and search index rebuilt.\n")

    if llm_engine:
        llm_engine.close()


if __name__ == "__main__":
    main()
