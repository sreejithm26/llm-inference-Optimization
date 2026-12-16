"""vLLM backend using AsyncLLMEngine for continuous batching and true TTFT/ITL."""

from __future__ import annotations

import asyncio
import gc
import time
import uuid
from typing import Any

import torch

from llm_opt.backends.base import InferenceBackend
from llm_opt.config import RunTarget
from llm_opt.memory import get_nvml_used_mb
from llm_opt.metrics import RequestSample


class VllmBackend(InferenceBackend):
    """vLLM inference backend supporting PagedAttention, FP16, AWQ, GPTQ, BnB, and FP8."""

    def __init__(self, target: RunTarget) -> None:
        super().__init__(target)
        self.engine: Any = None
        self.tokenizer: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def _get_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
        return self._loop

    def load(self) -> None:
        from transformers import AutoTokenizer
        from vllm import AsyncEngineArgs, AsyncLLMEngine

        baseline_nvml = get_nvml_used_mb()
        quant = self.target.quantization.lower()
        engine_kwargs: dict[str, Any] = {
            "model": self.target.model_id,
            "dtype": self.target.dtype,
            "max_model_len": self.target.max_model_len,
            "gpu_memory_utilization": self.target.gpu_memory_utilization,
            "enforce_eager": self.target.enforce_eager,
            "trust_remote_code": True,
            "disable_log_stats": True,
        }

        if quant in ("awq", "gptq", "fp8", "bitsandbytes"):
            engine_kwargs["quantization"] = quant
        elif quant in ("int4", "int4_nf4", "nf4", "int8"):
            engine_kwargs["quantization"] = "bitsandbytes"
            engine_kwargs["load_format"] = "bitsandbytes"
        elif quant not in ("fp16", "bf16", "auto"):
            engine_kwargs["quantization"] = quant

        engine_kwargs.update(self.target.extra)
        engine_args = AsyncEngineArgs(**engine_kwargs)
        self.engine = AsyncLLMEngine.from_engine_args(engine_args)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.target.model_id,
            trust_remote_code=True,
        )
        # Trigger one tiny init check and capture NVML footprint
        self.model_load_vram_mb = round(max(0.0, get_nvml_used_mb() - baseline_nvml), 2)

    def unload(self) -> None:
        if self.engine is not None:
            shutdown = getattr(self.engine, "shutdown", None)
            if callable(shutdown):
                shutdown()
            del self.engine
        self.engine = None
        self.tokenizer = None
        if self._loop is not None and not self._loop.is_closed():
            self._loop.close()
        self._loop = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    async def _run_one_async(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
    ) -> RequestSample:
        from vllm import SamplingParams

        assert self.engine is not None
        params = SamplingParams(
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=1.0 if temperature == 0.0 else 0.95,
        )
        request_id = f"req-{uuid.uuid4().hex}"
        t_start = time.perf_counter()
        first_token_time: float | None = None
        prev_token_time: float | None = None
        itl_ms_list: list[float] = []
        last_output_tokens = 0
        prompt_tokens = 0

        async for output in self.engine.generate(prompt, params, request_id):
            now = time.perf_counter()
            if output.prompt_token_ids is not None:
                prompt_tokens = len(output.prompt_token_ids)
            if output.outputs:
                cur_tokens = len(output.outputs[0].token_ids)
                if cur_tokens > last_output_tokens:
                    if first_token_time is None:
                        first_token_time = now
                    elif prev_token_time is not None:
                        delta_ms = (now - prev_token_time) * 1000.0
                        token_diff = max(1, cur_tokens - last_output_tokens)
                        itl_ms_list.extend([delta_ms / token_diff] * token_diff)
                    prev_token_time = now
                    last_output_tokens = cur_tokens

        t_end = time.perf_counter()
        ttft_ms = ((first_token_time or t_end) - t_start) * 1000.0
        e2e_ms = (t_end - t_start) * 1000.0

        return RequestSample(
            prompt_tokens=prompt_tokens,
            output_tokens=max(1, last_output_tokens),
            ttft_ms=ttft_ms,
            e2e_latency_ms=e2e_ms,
            itl_ms_list=itl_ms_list,
        )

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float = 0.0,
    ) -> RequestSample:
        loop = self._get_loop()
        return loop.run_until_complete(
            self._run_one_async(prompt, max_new_tokens, temperature)
        )

    def run_concurrent(
        self,
        prompts: list[str],
        max_new_tokens: int,
        concurrency: int,
        temperature: float = 0.0,
    ) -> tuple[list[RequestSample], float]:
        async def _runner() -> tuple[list[RequestSample], float]:
            sem = asyncio.Semaphore(concurrency)

            async def _bounded(p: str) -> RequestSample:
                async with sem:
                    return await self._run_one_async(p, max_new_tokens, temperature)

            t0 = time.perf_counter()
            samples = await asyncio.gather(*(_bounded(p) for p in prompts))
            wall = time.perf_counter() - t0
            return list(samples), wall

        loop = self._get_loop()
        return loop.run_until_complete(_runner())

    def generate_batch_texts(
        self,
        prompts: list[str],
        max_new_tokens: int,
        temperature: float = 0.0,
    ) -> list[str]:
        from vllm import SamplingParams

        assert self.engine is not None
        params = SamplingParams(
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=1.0 if temperature == 0.0 else 0.95,
        )

        async def _one_text(prompt: str) -> str:
            req_id = f"eval-{uuid.uuid4().hex}"
            final_text = ""
            async for output in self.engine.generate(prompt, params, req_id):
                if output.outputs:
                    final_text = output.outputs[0].text
            return final_text

        async def _all() -> list[str]:
            sem = asyncio.Semaphore(8)

            async def _bounded(p: str) -> str:
                async with sem:
                    return await _one_text(p)

            return list(await asyncio.gather(*(_bounded(p) for p in prompts)))

        return self._get_loop().run_until_complete(_all())

    def compute_text_nll(self, token_ids: list[int]) -> tuple[float, int] | None:
        from vllm import SamplingParams

        assert self.engine is not None and self.tokenizer is not None
        text = self.tokenizer.decode(token_ids, skip_special_tokens=False)
        params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1)

        async def _eval() -> tuple[float, int] | None:
            req_id = f"ppl-{uuid.uuid4().hex}"
            final_out = None
            async for output in self.engine.generate(text, params, req_id):
                final_out = output
            if final_out is None or not final_out.prompt_logprobs:
                return None
            nll = 0.0
            count = 0
            for pos_logprobs in final_out.prompt_logprobs[1:]:
                if not pos_logprobs:
                    continue
                chosen = next(iter(pos_logprobs.values()))
                logp = getattr(chosen, "logprob", None)
                if logp is not None:
                    nll -= float(logp)
                    count += 1
            return (nll, count) if count > 0 else None

        return self._get_loop().run_until_complete(_eval())
