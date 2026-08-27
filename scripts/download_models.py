#!/usr/bin/env python3
"""
Model Downloader Utility
Downloads Piper TTS voices, Whisper STT model, and local GGUF LLMs (Gemma 4, Gemma 2, Llama).
"""

import os
import sys
from pathlib import Path
import requests
from rich.console import Console
from rich.progress import Progress, TextColumn, BarColumn, DownloadColumn, TransferSpeedColumn, TimeRemainingColumn

console = Console()

PIPER_VOICE_URLS = {
    "en_US-lessac-medium": {
        "onnx": "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx",
        "json": "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
    },
    "en_GB-alan-medium": {
        "onnx": "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium/en_GB-alan-medium.onnx",
        "json": "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium/en_GB-alan-medium.onnx.json",
    },
    "en_US-amy-medium": {
        "onnx": "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx",
        "json": "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx.json",
    },
    "en_GB-cori-medium": {
        "onnx": "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/cori/medium/en_GB-cori-medium.onnx",
        "json": "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/cori/medium/en_GB-cori-medium.onnx.json",
    },
}

LLM_PRESETS = {
    "gemma4-26b-a4b": {
        "url": "https://huggingface.co/bartowski/google_gemma-4-26B-A4B-it-GGUF/resolve/main/google_gemma-4-26B-A4B-it-Q4_K_M.gguf",
        "filename": "google_gemma-4-26B-A4B-it-Q4_K_M.gguf",
        "description": "Google Gemma 4 26B A4B-it Q4_K_M (26B MoE / 4B active, ~17GB)",
    },
    "gemma4-26b-a4b-q3": {
        "url": "https://huggingface.co/bartowski/google_gemma-4-26B-A4B-it-GGUF/resolve/main/google_gemma-4-26B-A4B-it-Q3_K_M.gguf",
        "filename": "google_gemma-4-26B-A4B-it-Q3_K_M.gguf",
        "description": "Google Gemma 4 26B A4B-it Q3_K_M (26B MoE / 4B active, ~13GB)",
    },
    "gemma4-e4b": {
        "url": "https://huggingface.co/bartowski/google_gemma-4-E4B-it-GGUF/resolve/main/google_gemma-4-E4B-it-Q4_K_M.gguf",
        "filename": "google_gemma-4-E4B-it-Q4_K_M.gguf",
        "description": "Google Gemma 4 E4B-it Q4_K_M (High reasoning dense model)",
    },
    "gemma4-e2b": {
        "url": "https://huggingface.co/bartowski/google_gemma-4-E2B-it-GGUF/resolve/main/google_gemma-4-E2B-it-Q4_K_M.gguf",
        "filename": "google_gemma-4-E2B-it-Q4_K_M.gguf",
        "description": "Google Gemma 4 E2B-it Q4_K_M (Ultra-fast edge model, lowest latency)",
    },
    "gemma2-2b": {
        "url": "https://huggingface.co/bartowski/gemma-2-2b-it-GGUF/resolve/main/gemma-2-2b-it-Q4_K_M.gguf",
        "filename": "gemma-2-2b-it-Q4_K_M.gguf",
        "description": "Google Gemma 2 2B-it Q4_K_M (Blazing fast ~1.7GB model)",
    },
    "llama3.2-3b": {
        "url": "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "filename": "Llama-3.2-3B-Instruct.Q4_K_M.gguf",
        "description": "Llama 3.2 3B Instruct Q4_K_M (~2.0GB model)",
    },
}

DEFAULT_LLM_KEY = "gemma4-e2b"


def download_file(url: str, dest_path: Path, description: str):
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        console.print(f"[green]✓[/green] [dim]Already downloaded:[/dim] {dest_path.name}")
        return

    console.print(f"[cyan]↓[/cyan] Downloading {description} -> {dest_path.name}...")
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, stream=True, headers=headers)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))

    with Progress(
        TextColumn("[bold blue]{task.fields[filename]}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("download", total=total_size, filename=dest_path.name)
        with open(dest_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
                    progress.update(task, advance=len(chunk))

    console.print(f"[bold green]✓ Download complete:[/bold green] {dest_path}")


def setup_tts_voices(target_dir: Path, voices=None):
    console.print("\n[bold magenta]=== Setting Up Piper TTS Voices ===[/bold magenta]")
    if voices is None:
        voices = ["en_US-lessac-medium", "en_GB-alan-medium"]
    
    for voice_name in voices:
        if voice_name not in PIPER_VOICE_URLS:
            console.print(f"[yellow]Warning: Voice '{voice_name}' not in preset catalog. Skipping.[/yellow]")
            continue
        voice_info = PIPER_VOICE_URLS[voice_name]
        download_file(voice_info["onnx"], target_dir / f"{voice_name}.onnx", f"Piper Voice ({voice_name}) ONNX")
        download_file(voice_info["json"], target_dir / f"{voice_name}.onnx.json", f"Piper Voice ({voice_name}) Config")


def setup_stt_model(target_dir: Path, model_size: str = "base.en"):
    console.print("\n[bold magenta]=== Setting Up Whisper STT Model ===[/bold magenta]")
    target_dir.mkdir(parents=True, exist_ok=True)
    from faster_whisper import WhisperModel
    console.print(f"Pre-caching Faster-Whisper '{model_size}' model to {target_dir}...")
    _ = WhisperModel(model_size, device="cpu", compute_type="int8", download_root=str(target_dir))
    console.print(f"[bold green]✓ Whisper STT '{model_size}' ready![/bold green]")


def setup_llm_model(target_dir: Path, model_key: str = DEFAULT_LLM_KEY):
    console.print(f"\n[bold magenta]=== Setting Up Local Gemma LLM Model ({model_key}) ===[/bold magenta]")
    if model_key not in LLM_PRESETS:
        console.print(f"[red]Error: Unknown model key '{model_key}'. Available: {list(LLM_PRESETS.keys())}[/red]")
        sys.exit(1)

    preset = LLM_PRESETS[model_key]
    dest = target_dir / preset["filename"]
    download_file(preset["url"], dest, preset["description"])


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    tts_dir = base_dir / "models" / "tts"
    stt_dir = base_dir / "models" / "stt"
    llm_dir = base_dir / "models" / "llm"

    import argparse
    parser = argparse.ArgumentParser(description="Download offline models for Local Character Tool")
    parser.add_argument("--tts", action="store_true", help="Download Piper TTS voices")
    parser.add_argument("--stt", action="store_true", help="Download Whisper STT model")
    parser.add_argument("--llm", action="store_true", help="Download default Gemma 4 LLM model")
    parser.add_argument("--model", default=DEFAULT_LLM_KEY, choices=list(LLM_PRESETS.keys()), help="Choose LLM preset (default: gemma4-e2b)")
    parser.add_argument("--all", action="store_true", help="Download all models")
    parser.add_argument("--voices", nargs="+", default=["en_US-lessac-medium", "en_GB-alan-medium"], help="Voices to download")

    args = parser.parse_args()

    if not (args.tts or args.stt or args.llm or args.all):
        args.all = True

    if args.all or args.tts:
        setup_tts_voices(tts_dir, args.voices)
    if args.all or args.stt:
        setup_stt_model(stt_dir, "base.en")
    if args.all or args.llm:
        setup_llm_model(llm_dir, model_key=args.model)

    console.print("\n[bold green]✓ All requested offline models are ready in ./models/[/bold green]\n")
