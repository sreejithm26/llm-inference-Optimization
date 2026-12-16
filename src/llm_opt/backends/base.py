"""Abstract inference backend contract shared by HF, vLLM, and TensorRT-LLM."""

from __future__ import annotations

from abc import ABC, abstractmethod

from llm_opt.config import RunTarget
from llm_opt.metrics import RequestSample


class InferenceBackend(ABC):
    """Unified interface for benchmarking and evaluating an LLM inference engine."""

    def __init__(self, target: RunTarget) -> None:
        self.target = target
        self.model_load_vram_mb: float = 0.0

    @abstractmethod
    def load(self) -> None:
        """Load model weights / compiled engine onto GPU and record memory footprint."""

    @abstractmethod
    def unload(self) -> None:
        """Release GPU memory and clean up engine workers."""

    @abstractmethod
    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float = 0.0,
    ) -> RequestSample:
        """Run one streaming request and capture TTFT, ITL list, and E2E latency."""

    @abstractmethod
    def run_concurrent(
        self,
        prompts: list[str],
        max_new_tokens: int,
        concurrency: int,
        temperature: float = 0.0,
    ) -> tuple[list[RequestSample], float]:
        """Execute `prompts` at target concurrency and return (samples, wall_time_s)."""

    def generate_batch_texts(
        self,
        prompts: list[str],
        max_new_tokens: int,
        temperature: float = 0.0,
    ) -> list[str]:
        """Generate completion strings for downstream accuracy evaluation."""
        raise NotImplementedError

    def compute_text_nll(self, token_ids: list[int]) -> tuple[float, int] | None:
        """Return (sum_nll, num_predicted_tokens) if supported by the backend, else None."""
        return None
