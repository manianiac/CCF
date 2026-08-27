#!/usr/bin/env python3
"""
Lil' Timmy Web Interface & Memory Bank Launcher.
Starts a local web application on http://localhost:8080 where users can chat with Timmy,
search Guild Regulations & Setting Lore, inspect user dossiers, and manage memories.
"""

import sys
import argparse
import webbrowser
from rich.console import Console

from src.web.server import run_web_server

console = Console()


def main():
    parser = argparse.ArgumentParser(
        description="Lil' Timmy Web Interface & EverOS Knowledge Explorer."
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host interface to bind to (default: 0.0.0.0, open to local network)",
    )
    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=8080,
        help="Port number (default: 8080)",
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
        help="Default active user (default: None / unidentified)",
    )
    parser.add_argument(
        "--tunnel",
        action="store_true",
        help="Launch an encrypted public Cloudflare Tunnel (HTTPS) automatically",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Automatically open web browser on startup",
    )

    args = parser.parse_args()

    if args.tunnel:
        import subprocess
        cmd = [sys.executable, "tunnel.py", "-p", str(args.port), "--character", args.character, "--config", args.config]
        if args.user:
            cmd.extend(["-u", args.user])
        try:
            subprocess.run(cmd)
        except KeyboardInterrupt:
            pass
        return

    if args.open:
        url = f"http://{args.host}:{args.port}"
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        run_web_server(
            host=args.host,
            port=args.port,
            character_config=args.character,
            system_config=args.config,
            default_user=args.user,
        )
    except (KeyboardInterrupt, SystemExit):
        console.print("\n[dim]Web server stopped. May your desk remain untouched.[/dim]")
    except Exception as e:
        console.print(f"[bold red]Web Server Error:[/bold red] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
