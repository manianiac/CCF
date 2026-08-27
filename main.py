#!/usr/bin/env python3
"""
Main Entrypoint for Local AI Character Tool.
Runs 100% offline using Llama.cpp, EverOS memory, Piper TTS, and Faster-Whisper.
"""

import sys
import argparse
from pathlib import Path
import sounddevice as sd
from rich.console import Console
from rich.table import Table

console = Console()


def list_audio_devices():
    """List available audio devices to help user select their Bluetooth speaker/mic."""
    import sounddevice as sd
    devices = sd.query_devices()
    default_in = sd.default.device[0]
    default_out = sd.default.device[1]

    table = Table(title="Available Audio Devices", border_style="cyan")
    table.add_column("ID", justify="right", style="cyan", no_wrap=True)
    table.add_column("Device Name", style="white")
    table.add_column("Inputs", justify="center", style="green")
    table.add_column("Outputs", justify="center", style="yellow")
    table.add_column("Status", style="magenta")

    for i, dev in enumerate(devices):
        status = []
        if i == default_in:
            status.append("Default Input")
        if i == default_out:
            status.append("Default Output")
        
        table.add_row(
            str(i),
            dev["name"],
            str(dev["max_input_channels"]),
            str(dev["max_output_channels"]),
            ", ".join(status) if status else "",
        )

    console.print(table)
    console.print("\n[dim]To use a specific device, update 'input_device' or 'output_device' in [bold]config.yaml[/bold][/dim]\n")


def main():
    parser = argparse.ArgumentParser(
        description="Local AI Character Assistant with Llama.cpp, EverOS, and Piper TTS."
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Launch modern Web UI & EverOS Knowledge Explorer (default port 8080)",
    )
    parser.add_argument(
        "--tunnel",
        action="store_true",
        help="Launch Web UI with an encrypted public Cloudflare Tunnel (HTTPS)",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host interface for Web UI (default: 0.0.0.0, open to local network)",
    )
    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=8080,
        help="Port number for Web UI (default: 8080)",
    )
    parser.add_argument(
        "--text-only",
        "--no-voice",
        action="store_true",
        dest="text_only",
        help="Run AI Character + EverOS Memory only (zero audio/voice dependencies)",
    )
    parser.add_argument(
        "--text",
        action="store_true",
        help="Run in interactive text mode (with Piper TTS audio responses)",
    )
    parser.add_argument(
        "--user",
        "-u",
        type=str,
        default=None,
        help="Target user profile (default: None, starts as unidentified meat-sack)",
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Run offline models downloader (Whisper, Piper, and LLM)",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available microphone and speaker devices",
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

    args = parser.parse_args()

    if args.list_devices:
        list_audio_devices()
        return

    if args.setup:
        import subprocess
        subprocess.run([sys.executable, "scripts/download_models.py", "--all"])
        return

    try:
        if args.tunnel:
            import subprocess
            cmd = [sys.executable, "tunnel.py", "-p", str(args.port), "--character", args.character, "--config", args.config]
            if args.user:
                cmd.extend(["-u", args.user])
            subprocess.run(cmd)
        elif args.web:
            from src.web.server import run_web_server
            run_web_server(
                host=args.host,
                port=args.port,
                character_config=args.character,
                system_config=args.config,
                default_user=args.user,
            )
        elif args.text_only:
            from src.core.text_session import AIMemorySession
            session = AIMemorySession(
                character_config_path=args.character,
                system_config_path=args.config,
                default_user=args.user,
            )
            session.start_interactive_loop()
        else:
            from src.core.dialogue_manager import DialogueManager
            dm = DialogueManager(
                character_config_path=args.character,
                system_config_path=args.config,
                text_only=args.text,
            )

            if args.text:
                dm.start_interactive_text_loop()
            else:
                dm.start_voice_loop()

    except FileNotFoundError as e:
        console.print(f"\n[bold red]Configuration or Model Error:[/bold red] {e}")
        console.print("\n[yellow]Tip: Run [bold]python scripts/download_models.py --llm[/bold] to download the local model.[/yellow]\n")
        sys.exit(1)
    except KeyboardInterrupt:
        console.print("\n[dim]Session closed.[/dim]")


if __name__ == "__main__":
    main()
