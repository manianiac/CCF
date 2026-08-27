"""
Local LLM Inference Engine using llama-cpp-python.
Provides Metal GPU acceleration and structured generation.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional, Iterator, Union
from llama_cpp import Llama
from rich.console import Console

console = Console()


class LocalLLMEngine:
    def __init__(
        self,
        model_path: Union[str, Path] = "./models/llm/google_gemma-4-E2B-it-Q4_K_M.gguf",
        n_ctx: int = 8192,
        n_gpu_layers: int = -1,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 1024,
        n_batch: int = 512,
        n_ubatch: int = 256,
        flash_attn: bool = False,
    ):
        self.model_path = Path(model_path)
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.n_batch = n_batch
        self.n_ubatch = n_ubatch
        self.flash_attn = flash_attn

        self.llm: Optional[Llama] = None
        self._load_model()

    def _load_model(self):
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"LLM model not found at {self.model_path}.\n"
                f"Please place your GGUF model in {self.model_path.parent} or run "
                f"'python scripts/download_models.py --llm' to fetch the default model."
            )

        console.print(f"[cyan]Loading GGUF LLM from {self.model_path} (Context: {self.n_ctx}, Metal GPU offload: {self.n_gpu_layers})...[/cyan]")
        
        # Performance tuning for fast inference on Apple Silicon Unified Memory
        llama_kwargs = {
            "model_path": str(self.model_path),
            "n_ctx": self.n_ctx,
            "n_gpu_layers": self.n_gpu_layers,
            "n_batch": self.n_batch,
            "n_ubatch": self.n_ubatch,
            "use_mmap": True,
            "verbose": False,
            "flash_attn": self.flash_attn,
        }

        try:
            self.llm = Llama(**llama_kwargs)
        except Exception as e:
            console.print(f"[yellow]Retrying LLM init without custom flags ({e})...[/yellow]")
            llama_kwargs["flash_attn"] = False
            self.llm = Llama(**llama_kwargs)

        console.print("[bold green]✓ Local LLM engine initialized successfully (Metal GPU accelerated).[/bold green]")

    def generate_chat_response(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[float] = None,
    ) -> str:
        """
        Run local chat completion.
        """
        if not self.llm:
            raise RuntimeError("LLM model is not loaded.")

        full_messages = [{"role": "system", "content": system_prompt}] + messages

        response = self.llm.create_chat_completion(
            messages=full_messages,
            temperature=temperature or self.temperature,
            top_p=self.top_p,
            max_tokens=max_tokens or self.max_tokens,
        )

        return response["choices"][0]["message"]["content"]

    def close(self):
        """Explicitly release the llama.cpp Metal context and resources."""
        if hasattr(self, "llm") and self.llm is not None:
            try:
                if hasattr(self.llm, "close"):
                    self.llm.close()
                del self.llm
                self.llm = None
            except Exception:
                pass
            import gc
            gc.collect()

    def __del__(self):
        self.close()
