"""INT4 AWQ calibration and export module."""

from __future__ import annotations

from pathlib import Path


def quantize_awq(
    model_id: str,
    output_dir: str | Path,
    w_bit: int = 4,
    group_size: int = 128,
    zero_point: bool = True,
    version: str = "GEMM",
) -> Path:
    """Quantize a CausalLM model to INT4 AWQ and save weights + tokenizer."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    try:
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "autoawq is required for local AWQ calibration (`pip install autoawq`). "
            "Alternatively, benchmark official *-AWQ Hugging Face checkpoints directly."
        ) from exc

    quant_config = {
        "zero_point": zero_point,
        "q_group_size": group_size,
        "w_bit": w_bit,
        "version": version,
    }
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoAWQForCausalLM.from_pretrained(model_id, trust_remote_code=True)
    model.quantize(tokenizer, quant_config=quant_config)
    model.save_quantized(str(out))
    tokenizer.save_pretrained(str(out))
    return out
