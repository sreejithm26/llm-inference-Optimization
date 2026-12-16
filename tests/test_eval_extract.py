"""Unit tests for GSM8K answer extraction."""

from llm_opt.eval.accuracy import extract_gsm8k_answer


def test_extract_gsm8k_hash_marker():
    assert extract_gsm8k_answer("Step 1: 2+2=4.\n#### 4") == "4"
    assert extract_gsm8k_answer("Total cost is $1,250.\n#### 1,250") == "1250"


def test_extract_gsm8k_boxed():
    assert extract_gsm8k_answer("Therefore the answer is \\boxed{42}.") == "42"


def test_extract_gsm8k_fallback_last_number():
    assert extract_gsm8k_answer("First 10, then 5, so 15.") == "15"
    assert extract_gsm8k_answer("No numbers here") is None
