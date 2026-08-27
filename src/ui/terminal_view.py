"""
Rich Terminal User Interface for Local AI Character Assistant.
Renders live audio status, character thoughts, mood indicators, and dialogue.
"""

from typing import List, Optional
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.table import Table
from rich.layout import Layout
from rich.live import Live

console = Console()


class TerminalView:
    def __init__(self, character_name: str = "Aria"):
        self.character_name = character_name
        self.console = console

    def display_banner(
        self,
        character_name: str,
        tagline: str,
        voice_model: str,
        wakeword: str,
        offline_status: bool = True,
    ):
        """Display initial startup banner."""
        banner_text = Text()
        banner_text.append(f"✦ {character_name.upper()} ✦", style="bold cyan")
        banner_text.append(f" — {tagline}\n\n", style="italic white")
        
        banner_text.append("• TTS Voice: ", style="dim")
        banner_text.append(f"{voice_model}\n", style="bold green")
        
        banner_text.append("• Wake-Word: ", style="dim")
        banner_text.append(f"'{wakeword}' (or speak when active)\n", style="bold yellow")
        
        banner_text.append("• Mode: ", style="dim")
        banner_text.append("100% Offline Local Pipeline (Apple Silicon Metal + Whisper + Piper + EverOS)\n", style="bold magenta")

        panel = Panel(
            banner_text,
            title="[bold blue]Local Multi-Aspect Character Assistant[/bold blue]",
            border_style="cyan",
            padding=(1, 2),
        )
        self.console.print(panel)

    def print_status(self, status_msg: str, style: str = "yellow"):
        """Print transient status update."""
        self.console.print(f"[{style}]●[/{style}] {status_msg}")

    def render_audio_meter(self, level: float, state: str) -> str:
        """Render a mini ASCII audio level bar."""
        bars = int(min(1.0, level * 20) * 15)
        meter = "█" * bars + "░" * (15 - bars)
        return f"[{meter}] {state}"

    def print_user_utterance(self, text: str):
        """Print recognized user voice transcription."""
        panel = Panel(
            Text(text, style="bold white"),
            title="[bold green]You (Spoken)[/bold green]",
            border_style="green",
            padding=(0, 1),
        )
        self.console.print(panel)

    def print_character_turn(
        self,
        spoken: str,
        thought: str = "",
        emotion: str = "neutral",
        recalled_memories: Optional[List[str]] = None,
    ):
        """Print character reflection, mood badge, and spoken response."""
        content = Text()

        # Mood badge
        if emotion:
            content.append(f"Emotion: ", style="dim")
            content.append(f"[{emotion.capitalize()}]\n\n", style="bold magenta")

        # Internal thought (if present)
        if thought:
            content.append("Internal Thought:\n", style="italic dim cyan")
            content.append(f"  › {thought}\n\n", style="italic cyan")

        # Recalled memory notes
        if recalled_memories:
            content.append("EverOS Memories Recalled:\n", style="italic dim yellow")
            for mem in recalled_memories:
                content.append(f"  • {mem}\n", style="dim yellow")
            content.append("\n")

        # Spoken Response
        content.append(f"{spoken}", style="bold white")

        panel = Panel(
            content,
            title=f"[bold cyan]{self.character_name}[/bold cyan]",
            border_style="cyan",
            padding=(1, 2),
        )
        self.console.print(panel)
