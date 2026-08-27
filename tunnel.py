#!/usr/bin/env python3
"""
Lil' Timmy Telepathic Nexus — Public Cloudflare Tunnel Launcher.
Spawns the local web server and an encrypted Cloudflare Tunnel simultaneously,
displaying a secure, shareable HTTPS URL without needing port forwarding.
"""

import sys
import os
import re
import time
import shutil
import signal
import subprocess
import threading
import argparse
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from src.web.server import run_web_server, get_local_ip_addresses

console = Console()


def find_cloudflared() -> str:
    """Locate cloudflared binary on the system."""
    binary = shutil.which("cloudflared")
    if binary:
        return binary
    for candidate in ["/opt/homebrew/bin/cloudflared", "/usr/local/bin/cloudflared"]:
        if os.path.exists(candidate):
            return candidate
    return ""


def main():
    parser = argparse.ArgumentParser(
        description="Launch Lil' Timmy Web UI + Cloudflare HTTPS Tunnel."
    )
    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=8080,
        help="Port number for local server (default: 8080)",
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
        help="Default active user profile (default: None / unidentified)",
    )

    args = parser.parse_args()

    # 1. Verify cloudflared binary
    cf_path = find_cloudflared()
    if not cf_path:
        console.print("[bold red]Error: 'cloudflared' binary not found on your system.[/bold red]")
        console.print("Install it with: [bold cyan]brew install cloudflared[/bold cyan]\n")
        sys.exit(1)

    # 2. Start Web Server in a background daemon thread
    server_thread = threading.Thread(
        target=run_web_server,
        kwargs={
            "host": "127.0.0.1",
            "port": args.port,
            "character_config": args.character,
            "system_config": args.config,
            "default_user": args.user,
        },
        daemon=True,
    )
    server_thread.start()
    time.sleep(1.0)

    # 3. Launch Cloudflare Tunnel subprocess
    console.print(f"[cyan]Establishing encrypted Cloudflare Tunnel to port {args.port}...[/cyan]")
    cmd = [cf_path, "tunnel", "--url", f"http://127.0.0.1:{args.port}"]
    
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    tunnel_url = None
    url_pattern = re.compile(r"https://[a-zA-Z0-9\-]+\.trycloudflare\.com")

    # Read stderr where cloudflared outputs the tunnel URL
    def monitor_tunnel_output():
        nonlocal tunnel_url
        for line in proc.stderr:
            match = url_pattern.search(line)
            if match and not tunnel_url:
                tunnel_url = match.group(0)
                break

    monitor_thread = threading.Thread(target=monitor_tunnel_output, daemon=True)
    monitor_thread.start()

    # Wait up to 15 seconds for URL
    start_time = time.time()
    with console.status("[magenta]Acquiring secure public domain from Cloudflare...[/magenta]"):
        while not tunnel_url and time.time() - start_time < 15:
            time.sleep(0.3)

    local_ips = get_local_ip_addresses()
    lan_display = f"http://{local_ips[0]}:{args.port}" if local_ips else f"http://localhost:{args.port}"

    # Display Rich Nexus Banner
    banner = Text()
    banner.append("💀 LIL' TIMMY TELEPATHIC NEXUS — PUBLIC TUNNEL LIVE 💀\n\n", style="bold cyan")
    if tunnel_url:
        banner.append("🌐 Public HTTPS URL:  ", style="bold green")
        banner.append(f"{tunnel_url}\n", style="bold underline white on blue")
        banner.append("   (Share this secure link with anyone worldwide!)\n\n", style="italic green")
    else:
        banner.append("⚠️ Tunnel URL pending... Check cloudflared output.\n\n", style="bold yellow")

    banner.append("🏠 Local Browser:      ", style="dim")
    banner.append(f"http://localhost:{args.port}\n", style="cyan")
    banner.append("📱 Local Network (LAN): ", style="dim")
    banner.append(f"{lan_display}\n\n", style="cyan")
    banner.append("Press Ctrl+C to close the tunnel and server.", style="dim")

    panel = Panel(
        banner,
        title="[bold gold1]Guild of the Black Sky Telepathic Link[/bold gold1]",
        border_style="cyan",
        padding=(1, 2),
    )
    console.print(panel)

    def shutdown_handler(sig, frame):
        console.print("\n[dim]Closing Cloudflare Tunnel and Web Server. May your desk remain untouched.[/dim]")
        try:
            proc.terminate()
            proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        # Exit cleanly bypassing macOS Metal C++ destructor assertions
        os._exit(0)

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)

    try:
        proc.wait()
    except (KeyboardInterrupt, Exception):
        shutdown_handler(None, None)


if __name__ == "__main__":
    main()
