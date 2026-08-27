#!/usr/bin/env python3
"""
CLI Tool for Merging Duplicate User Dossiers in Lil' Timmy's Memory Archives.
Transfers facts, dialogue episodes, and Knowledge Graph references,
runs deep deduplication, and removes the duplicate source profile.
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
        description="Merge duplicate user dossiers in Lil' Timmy's memory archives."
    )
    parser.add_argument("source", help="Source username to merge and delete (e.g. owain_fairwind)")
    parser.add_argument("target", help="Target canonical username to keep and update (e.g. owain)")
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

    args = parser.parse_args()
    config = load_config(Path(args.config))
    mem_cfg = config.get("memory", {})
    llm_cfg = config.get("llm", {})

    console.print(
        Panel.fit(
            f"[bold cyan]💀 LIL' TIMMY ARCANUM: MERGE USER DOSSIERS 💀[/bold cyan]\n"
            f"[dim]Merging source profile '[bold yellow]{args.source}[/bold yellow]' into canonical target '[bold green]{args.target}[/bold green]'...[/dim]",
            border_style="cyan",
        )
    )

    llm_engine = None
    if not args.no_llm:
        model_path = llm_cfg.get("model_path", "./models/llm/google_gemma-4-26B-A4B-it-Q4_K_M.gguf")
        if Path(model_path).exists():
            console.print("[cyan]✦ Initializing Local LLM Engine for Deep Fact Synthesis...[/cyan]")
            try:
                llm_engine = LocalLLMEngine(
                    model_path=model_path,
                    n_ctx=int(llm_cfg.get("n_ctx", 8192)),
                    n_gpu_layers=int(llm_cfg.get("n_gpu_layers", -1)),
                    temperature=0.3,
                    max_tokens=2048,
                    flash_attn=bool(llm_cfg.get("flash_attn", False)),
                )
            except Exception as e:
                console.print(f"[yellow]Could not initialize LLM: {e}. Falling back to rule-based deduplication.[/yellow]")

    memory_engine = EverOSMemoryEngine(
        store_dir=mem_cfg.get("store_dir", "./memories"),
        llm_engine=llm_engine,
    )

    result = memory_engine.merge_users(
        source_user=args.source,
        target_user=args.target,
        use_llm=bool(llm_engine),
    )

    if result.get("status") == "error":
        console.print(f"[bold red]✗ Merge Failed:[/bold red] {result.get('message')}")
        if llm_engine:
            llm_engine.close()
        sys.exit(1)

    table = Table(
        title=f"User Dossier Merge Result: {args.source} -> {args.target}",
        header_style="bold magenta",
        border_style="green",
    )
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="white")

    table.add_row("Source User (Deleted)", args.source)
    table.add_row("Target User (Preserved)", args.target)
    table.add_row("Total Raw Facts Merged", str(result.get("facts_merged", 0)))
    table.add_row("Final Synthesized Facts", str(result.get("final_facts_count", 0)))
    table.add_row("Episodes Transferred", str(result.get("episodes_moved", 0)))

    console.print(table)
    console.print(f"\n[bold green]✓ {result.get('message')}[/bold green]\n")

    if llm_engine:
        llm_engine.close()


if __name__ == "__main__":
    main()
