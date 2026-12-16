"""Vanilla Hugging Face Transformers backend with streaming TTFT/ITL and quantization."""

from __future__ import annotations

import gc
import threading
import time
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)

from llm_opt.backends.base import InferenceBackend
from llm_opt.config import RunTarget
from llm_opt.memory import get_nvml_used_mb, get_torch_peak_vram_mb
from llm_opt.metrics import RequestSample


def _resolve_torch_dtype(dtype_str: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
    }
    return mapping.get(dtype_str.lower(), torch.float16)


class HuggingFaceBackend(InferenceBackend):
    """Baseline Hugging Face Transformers runner supporting FP16/BF16, BnB INT8/INT4, AWQ, GPTQ."""

    def __init__(self, target: RunTarget) -> None:
        super().__init__(target)
        self.model: Any = None
        self.tokenizer: Any = None

    def load(self) -> None:
        baseline_nvml = get_nvml_used_mb()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        dtype = _resolve_torch_dtype(self.target.dtype)
        quant = self.target.quantization.lower()
        load_kwargs: dict[str, Any] = {
            "device_map": "auto" if torch.cuda.is_available() else "cpu",
            "trust_remote_code": True,
        }

        if quant == "int8":
            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif quant in ("int4", "int4_nf4", "nf4"):
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        elif quant in ("fp16", "bf16", "awq", "gptq"):
            load_kwargs["torch_dtype"] = dtype
        else:
            raise ValueError(f"Unsupported HF quantization mode: {self.target.quantization}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.target.model_id,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(
            self.target.model_id,
            **load_kwargs,
        )
        self.model.eval()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch_mem = get_torch_peak_vram_mb()
            nvml_delta = max(0.0, get_nvml_used_mb() - baseline_nvml)
            self.model_load_vram_mb = round(max(torch_mem, nvml_delta), 2)

    def unload(self) -> None:
        del self.model
        del self.tokenizer
        self.model = None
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
        assert self.model is not None and self.tokenizer is not None
        device = next(self.model.parameters()).device
        encoded = self.tokenizer(prompt, return_tensors="pt").to(device)
        prompt_tokens = int(encoded["input_ids"].shape[-1])

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        gen_kwargs: dict[str, Any] = {
            **encoded,
            "max_new_tokens": max_new_tokens,
            "streamer": streamer,
            "do_sample": temperature > 0.0,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature

        t_start = time.perf_counter()
        first_token_time: float | None = None
        prev_token_time: float | None = None
        itl_ms_list: list[float] = []
        chunks: list[str] = []

        def _run_generate() -> None:
            with torch.inference_mode():
                self.model.generate(**gen_kwargs)

        worker = threading.Thread(target=_run_generate, daemon=True)
        worker.start()

        for text_chunk in streamer:
            now = time.perf_counter()
            if first_token_time is None:
                first_token_time = now
            elif prev_token_time is not None:
                itl_ms_list.append((now - prev_token_time) * 1000.0)
            prev_token_time = now
            chunks.append(text_chunk)

        worker.join()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_end = time.perf_counter()

        generated_text = "".join(chunks)
        output_tokens = max(
            1,
            len(self.tokenizer.encode(generated_text, add_special_tokens=False)),
        )
        ttft_ms = ((first_token_time or t_end) - t_start) * 1000.0
        e2e_ms = (t_end - t_start) * 1000.0

        return RequestSample(
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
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
        """Vanilla HF simulates batched serving via static padding batches of size `concurrency`."""
        assert self.model is not None and self.tokenizer is not None
        device = next(self.model.parameters()).device
        orig_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"

        samples: list[RequestSample] = []
        t_wall_start = time.perf_counter()

        try:
            for start in range(0, len(prompts), concurrency):
                batch_prompts = prompts[start : start + concurrency]
                encoded = self.tokenizer(
                    batch_prompts,
                    return_tensors="pt",
                    padding=True,
                ).to(device)
                input_len = int(encoded["input_ids"].shape[-1])
                prompt_token_counts = [
                    int(mask.sum().item()) for mask in encoded["attention_mask"]
                ]

                t_batch_start = time.perf_counter()
                with torch.inference_mode():
                    outputs = self.model.generate(
                        **encoded,
                        max_new_tokens=max_new_tokens,
                        do_sample=temperature > 0.0,
                        pad_token_id=self.tokenizer.pad_token_id,
                    )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_batch_end = time.perf_counter()
                batch_ms = (t_batch_end - t_batch_start) * 1000.0

                for idx in range(len(batch_prompts)):
                    gen_ids = outputs[idx][input_len:]
                    non_pad = int((gen_ids != self.tokenizer.pad_token_id).sum().item())
                    out_toks = max(1, non_pad)
                    # Static batching holds all requests until longest finishes
                    samples.append(
                        RequestSample(
                            prompt_tokens=prompt_token_counts[idx],
                            output_tokens=out_toks,
                            ttft_ms=batch_ms / max(1, out_toks),
                            e2e_latency_ms=batch_ms,
                        )
                    )
        finally:
            self.tokenizer.padding_side = orig_padding_side

        wall_time_s = time.perf_counter() - t_wall_start
        return samples, wall_time_s

    def generate_batch_texts(
        self,
        prompts: list[str],
        max_new_tokens: int,
        temperature: float = 0.0,
    ) -> list[str]:
        assert self.model is not None and self.tokenizer is not None
        device = next(self.model.parameters()).device
        orig_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        results: list[str] = []
        batch_size = 4
        try:
            for start in range(0, len(prompts), batch_size):
                batch = prompts[start : start + batch_size]
                encoded = self.tokenizer(batch, return_tensors="pt", padding=True).to(device)
                input_len = int(encoded["input_ids"].shape[-1])
                with torch.inference_mode():
                    outputs = self.model.generate(
                        **encoded,
                        max_new_tokens=max_new_tokens,
                        do_sample=temperature > 0.0,
                        pad_token_id=self.tokenizer.pad_token_id,
                    )
                for row in outputs:
                    text = self.tokenizer.decode(row[input_len:], skip_special_tokens=True)
                    results.append(text)
        finally:
            self.tokenizer.padding_side = orig_padding_side
        return results

    def compute_text_nll(self, token_ids: list[int]) -> tuple[float, int] | None:
        assert self.model is not None
        device = next(self.model.parameters()).device
        input_tensor = torch.tensor([token_ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            outputs = self.model(input_tensor, labels=input_tensor)
            loss = float(outputs.loss.item())
        num_predicted = max(1, len(token_ids) - 1)
        return loss * num_predicted, num_predicted
