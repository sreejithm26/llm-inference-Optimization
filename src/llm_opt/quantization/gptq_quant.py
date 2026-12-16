"""INT4/INT8 GPTQ calibration and export module using WikiText-2 samples."""

from __future__ import annotations

from pathlib import Path


def _load_calibration_texts(num_samples: int = 128) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    texts = [row["text"] for row in ds if len(row["text"].strip()) > 100]
    return texts[:num_samples]


def quantize_gptq(
    model_id: str,
    output_dir: str | Path,
    bits: int = 4,
    group_size: int = 128,
    num_calib_samples: int = 64,
) -> Path:
    """Quantize a CausalLM model using GPTQ and save the quantized checkpoint."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    calib_texts = _load_calibration_texts(num_calib_samples)

    try:
        from gptqmodel import GPTQModel, QuantizeConfig

        quant_cfg = QuantizeConfig(bits=bits, group_size=group_size)
        model = GPTQModel.load(model_id, quant_cfg)
        model.quantize(calib_texts)
        model.save(str(out))
        return out
    except ImportError:
        pass

    from transformers import AutoModelForCausalLM, AutoTokenizer, GPTQConfig

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    gptq_cfg = GPTQConfig(
        bits=bits,
        group_size=group_size,
        dataset=calib_texts,
        tokenizer=tokenizer,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        quantization_config=gptq_cfg,
        trust_remote_code=True,
    )
    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))
    return out
