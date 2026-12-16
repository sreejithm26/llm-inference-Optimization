"""Backend registry for Hugging Face Transformers, vLLM, and TensorRT-LLM."""

from __future__ import annotations

from llm_opt.backends.base import InferenceBackend
from llm_opt.config import RunTarget


def create_backend(target: RunTarget) -> InferenceBackend:
    """Instantiate the appropriate InferenceBackend for `target.engine`."""
    engine = target.engine.lower()
    if engine == "hf":
        from llm_opt.backends.hf_backend import HuggingFaceBackend

        return HuggingFaceBackend(target)
    if engine == "vllm":
        from llm_opt.backends.vllm_backend import VllmBackend

        return VllmBackend(target)
    if engine in ("trtllm", "tensorrt-llm", "trt-llm"):
        from llm_opt.backends.trtllm_backend import TensorRtLlmBackend

        return TensorRtLlmBackend(target)
    raise ValueError(f"Unknown inference engine: {target.engine}")
