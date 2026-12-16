"""FP8 (Ada/Hopper) and INT8 SmoothQuant calibration helpers via llmcompressor / ModelOpt."""

from __future__ import annotations

from pathlib import Path

from llm_opt.memory import get_gpu_info


def quantize_fp8(
    model_id: str,
    output_dir: str | Path,
) -> Path:
    """Export an FP8 checkpoint using llmcompressor (requires SM >= 8.9 for native execution)."""
    gpu = get_gpu_info()
    if not gpu.supports_fp8:
        raise RuntimeError(
            f"FP8 execution requires SM >= 8.9 (Ada/Hopper). Detected SM {gpu.compute_capability} ({gpu.name})."
        )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    try:
        from llmcompressor.modifiers.quantization import QuantizationModifier
        from llmcompressor.transformers import oneshot
    except ImportError as exc:
        raise RuntimeError(
            "llmcompressor is required for FP8 export (`pip install llmcompressor`)."
        ) from exc

    recipe = QuantizationModifier(
        targets="Linear",
        scheme="FP8_DYNAMIC",
        ignore=["lm_head"],
    )
    oneshot(
        model=model_id,
        recipe=recipe,
        output_dir=str(out),
    )
    return out


def quantize_int8_smoothquant(
    model_id: str,
    output_dir: str | Path,
    num_calibration_samples: int = 128,
) -> Path:
    """Export an INT8 W8A8 SmoothQuant checkpoint via llmcompressor."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    try:
        from llmcompressor.modifiers.quantization import QuantizationModifier
        from llmcompressor.modifiers.smoothquant import SmoothQuantModifier
        from llmcompressor.transformers import oneshot
    except ImportError as exc:
        raise RuntimeError(
            "llmcompressor is required for W8A8 SmoothQuant (`pip install llmcompressor`)."
        ) from exc

    recipe = [
        SmoothQuantModifier(smoothing_strength=0.8),
        QuantizationModifier(
            targets="Linear",
            scheme="W8A8",
            ignore=["lm_head"],
        ),
    ]
    oneshot(
        model=model_id,
        dataset="open_platypus",
        recipe=recipe,
        output_dir=str(out),
        max_seq_length=512,
        num_calibration_samples=num_calibration_samples,
    )
    return out
