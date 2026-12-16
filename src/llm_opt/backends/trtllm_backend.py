"""TensorRT-LLM backend supporting compiled engines and HLAPI Python LLM."""

from __future__ import annotations

import gc
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch

from llm_opt.backends.base import InferenceBackend
from llm_opt.config import RunTarget
from llm_opt.memory import get_gpu_info, get_nvml_used_mb
from llm_opt.metrics import RequestSample


class TensorRtLlmBackend(InferenceBackend):
    """TensorRT-LLM backend supporting FP16, INT8 SmoothQuant, INT4 AWQ, and FP8."""

    def __init__(self, target: RunTarget) -> None:
        super().__init__(target)
        self.llm: Any = None
        self.tokenizer: Any = None

    def load(self) -> None:
        from tensorrt_llm import LLM
        from tensorrt_llm.llmapi import QuantAlgo, QuantConfig
        from transformers import AutoTokenizer

        gpu = get_gpu_info()
        quant = self.target.quantization.lower()
        if quant == "fp8" and not gpu.supports_fp8:
            raise RuntimeError(
                f"FP8 requires compute capability >= 8.9 (detected SM {gpu.compute_capability} on {gpu.name})."
            )

        baseline_nvml = get_nvml_used_mb()
        quant_map = {
            "fp16": QuantConfig(quant_algo=None),
            "bf16": QuantConfig(quant_algo=None),
            "fp8": QuantConfig(quant_algo=QuantAlgo.FP8, kv_cache_quant_algo=QuantAlgo.FP8),
            "int8": QuantConfig(quant_algo=QuantAlgo.W8A8_SQ_PER_CHANNEL),
            "int8_sq": QuantConfig(quant_algo=QuantAlgo.W8A8_SQ_PER_CHANNEL),
            "int4": QuantConfig(quant_algo=QuantAlgo.W4A16_AWQ),
            "awq": QuantConfig(quant_algo=QuantAlgo.W4A16_AWQ),
            "gptq": QuantConfig(quant_algo=QuantAlgo.W4A16_GPTQ),
        }
        if quant not in quant_map:
            raise ValueError(f"Unsupported TensorRT-LLM quantization: {self.target.quantization}")

        model_source = self.target.engine_dir or self.target.model_id
        llm_kwargs: dict[str, Any] = {
            "model": model_source,
            "dtype": self.target.dtype,
            "quant_config": quant_map[quant],
        }
        llm_kwargs.update(self.target.extra)
        self.llm = LLM(**llm_kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.target.model_id,
            trust_remote_code=True,
        )
        self.model_load_vram_mb = round(max(0.0, get_nvml_used_mb() - baseline_nvml), 2)

    def unload(self) -> None:
        if self.llm is not None:
            shutdown = getattr(self.llm, "shutdown", None)
            if callable(shutdown):
                shutdown()
            del self.llm
        self.llm = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float = 0.0,
    ) -> RequestSample:
        from tensorrt_llm import SamplingParams

        assert self.llm is not None and self.tokenizer is not None
        sampling_params = SamplingParams(
            max_tokens=max_new_tokens,
            temperature=temperature,
        )
        prompt_tokens = len(self.tokenizer.encode(prompt))

        t_start = time.perf_counter()
        first_token_time: float | None = None
        prev_token_time: float | None = None
        itl_ms_list: list[float] = []
        last_tokens = 0

        generate_async = getattr(self.llm, "generate_async", None)
        if callable(generate_async):
            import asyncio

            async def _stream() -> None:
                nonlocal first_token_time, prev_token_time, last_tokens
                future = generate_async(prompt, sampling_params=sampling_params, streaming=True)
                async for out in future:
                    now = time.perf_counter()
                    cur = len(out.outputs[0].token_ids)
                    if cur > last_tokens:
                        if first_token_time is None:
                            first_token_time = now
                        elif prev_token_time is not None:
                            itl_ms_list.append((now - prev_token_time) * 1000.0)
                        prev_token_time = now
                        last_tokens = cur

            asyncio.run(_stream())
        else:
            outputs = self.llm.generate([prompt], sampling_params=sampling_params)
            last_tokens = len(outputs[0].outputs[0].token_ids)

        t_end = time.perf_counter()
        e2e_ms = (t_end - t_start) * 1000.0
        ttft_ms = (
            (first_token_time - t_start) * 1000.0
            if first_token_time is not None
            else e2e_ms / max(1, last_tokens)
        )

        return RequestSample(
            prompt_tokens=prompt_tokens,
            output_tokens=max(1, last_tokens),
            ttft_ms=ttft_ms,
            e2e_latency_ms=e2e_ms,
            itl_ms_list=itl_ms_list,
        )

    def run_concurrent(
        self,
        prompts: list[str],
        max_new_tokens: int,
        concurrency: int,
        temperature: float = 0.0,
    ) -> tuple[list[RequestSample], float]:
        from tensorrt_llm import SamplingParams

        assert self.llm is not None and self.tokenizer is not None
        sampling_params = SamplingParams(
            max_tokens=max_new_tokens,
            temperature=temperature,
        )
        t_wall_start = time.perf_counter()
        samples: list[RequestSample] = []

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [
                pool.submit(self.generate_stream, p, max_new_tokens, temperature)
                for p in prompts
            ]
            for fut in futures:
                samples.append(fut.result())

        wall_time_s = time.perf_counter() - t_wall_start
        return samples, wall_time_s

    def generate_batch_texts(
        self,
        prompts: list[str],
        max_new_tokens: int,
        temperature: float = 0.0,
    ) -> list[str]:
        from tensorrt_llm import SamplingParams

        assert self.llm is not None
        sampling_params = SamplingParams(
            max_tokens=max_new_tokens,
            temperature=temperature,
        )
        outputs = self.llm.generate(prompts, sampling_params=sampling_params)
        return [o.outputs[0].text for o in outputs]
