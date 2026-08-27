#!/usr/bin/env python3
"""
Dedicated AI + Persistent Memory Terminal Interface.
Zero audio dependencies — runs Llama.cpp character cognition and EverOS long-term memory.
"""

import sys
import argparse
from pathlib import Path
from rich.console import Console

from src.core.text_session import AIMemorySession

console = Console()


def main():
    parser = argparse.ArgumentParser(
        description="Standalone AI Character + EverOS Persistent Memory REPL (No Voice/Audio)."
    )
    parser.add_argument(
        "--character",
        default="character.yaml",
        help="Path to character YAML configuration file (default: character.yaml)",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to system YAML configuration file (default: config.yaml)",
    )
    parser.add_argument(
        "--user",
        "-u",
        type=str,
        default=None,
        help="Start session with a specific user profile (default: None, starts as unidentified meat-sack)",
    )
    parser.add_argument(
        "--message",
        "-m",
        type=str,
        help="Send a single message to the character and print the response, then exit",
    )

    args = parser.parse_args()

    session = None
    try:
        session = AIMemorySession(
            character_config_path=args.character,
            system_config_path=args.config,
            default_user=args.user,
        )

        if args.message:
            session.process_turn(args.message)
        else:
            session.start_interactive_loop()

    except FileNotFoundError as e:
        console.print(f"\n[bold red]Configuration or Model Error:[/bold red] {e}")
        console.print("\n[yellow]Tip: Run [bold]python scripts/download_models.py --llm[/bold] to download the local model.[/yellow]\n")
        sys.exit(1)
    except KeyboardInterrupt:
        console.print("\n[dim]Session closed.[/dim]")
    finally:
        if session:
            session.close()
        import os
        os._exit(0)


if __name__ == "__main__":
    main()
