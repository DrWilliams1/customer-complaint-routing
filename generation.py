"""Local, zero-shot FLAN-T5 routing with strict output parsing.

The prompt and parser are fixed before evaluation. A score is an uncalibrated
next-token likelihood, not a calibrated class probability. Invalid outputs
must always go to review, regardless of the numeric threshold selected later.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


ROOT = Path(__file__).resolve().parent
MODEL_ID = "google/flan-t5-small"
MODEL_REVISION = "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"
MAX_NEW_TOKENS = 4
CODE_TO_LABEL = {
    "A": "checking_savings",
    "B": "credit_card",
    "C": "mortgage",
    "D": "debt_collection",
    "E": "student_loan",
}
PROMPT_PREFIX = (
    "Classify the financial product described in this customer complaint.\n"
    "Choose exactly one category code:\n"
    "A: Checking or savings account - deposits, withdrawals, transfers, or account fees.\n"
    "B: Credit card - card purchases, card bills, interest, or card disputes.\n"
    "C: Mortgage - a home loan, mortgage payments, refinancing, or foreclosure.\n"
    "D: Debt collection - a collector attempting to recover a debt.\n"
    "E: Student loan - borrowing or repayment for education.\n"
    "Reply with only the single uppercase letter A, B, C, D, or E.\n\n"
    "Complaint:\n"
)
PROMPT_SUFFIX = "\n\nCategory code:"


def build_prompt(text: str) -> str:
    """The only case-specific prompt content is the shared complaint prefix."""
    if not isinstance(text, str):
        raise TypeError("Complaint input must be a string.")
    return PROMPT_PREFIX + text + PROMPT_SUFFIX


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def code_token_ids(tokenizer) -> dict[str, int]:
    """Each allowed code must have one distinct canonical tokenizer token."""
    encoded = {code: tokenizer.encode(code, add_special_tokens=False) for code in CODE_TO_LABEL}
    if any(len(ids) != 1 for ids in encoded.values()):
        raise ValueError("The pinned code-token scoring protocol requires one token per code.")
    result = {code: ids[0] for code, ids in encoded.items()}
    if len(set(result.values())) != len(result):
        raise ValueError("Category codes must have distinct token IDs.")
    return result


def load_generator(model_path: str | Path | None = None):
    """Load CPU float32 weights only after verifying the pinned file hashes.

    Return order is (model, tokenizer). Thread counts are configured by the
    experiment runner, so this component does not change process-wide settings.
    """
    manifest = json.loads((ROOT / "generation_model_manifest.json").read_text(encoding="utf-8"))
    if manifest["repository"] != MODEL_ID or manifest["revision"] != MODEL_REVISION:
        raise ValueError("Unexpected generative model identity in the manifest.")
    source = model_path or os.environ.get("COMPLAINT_FLAN_MODEL_PATH")
    if source is None:
        source = snapshot_download(
            repo_id=MODEL_ID, revision=MODEL_REVISION,
            allow_patterns=list(manifest["files"]),
        )
    source = Path(source)
    for filename, expected in manifest["files"].items():
        if file_sha256(source / filename) != expected:
            raise ValueError(f"Generative model file differs from the pinned checkpoint: {filename}")
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, use_fast=True)
    code_token_ids(tokenizer)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        source, local_files_only=True, use_safetensors=True,
        dtype=torch.float32, attn_implementation="eager",
    ).cpu().eval()
    return model, tokenizer


def parse_code(raw_output: str) -> str | None:
    """Trim surrounding whitespace, then accept exactly one uppercase code."""
    stripped = raw_output.strip()
    return stripped if re.fullmatch(r"[ABCDE]", stripped) else None


@torch.inference_mode()
def predict_generative(
    texts: list[str], model, tokenizer, batch_size: int = 8, max_input_tokens: int = 512,
) -> list[dict]:
    """Generate and score each shared complaint prefix without hidden truncation.

    Inputs exceeding the token budget raise an error. The experiment runner
    must first choose a common text prefix that fits all compared models.
    Timers belong around this whole function, including tokenization and parsing.

    The returned raw_output and first_token_id are for private diagnostics.
    Do not publish invalid raw outputs or token IDs: a model can echo source text.
    """
    if batch_size < 1 or max_input_tokens < 1:
        raise ValueError("Batch size and token limit must be positive.")
    if next(model.parameters()).device.type != "cpu":
        raise ValueError("This reference generative protocol is CPU-only.")
    code_ids = code_token_ids(tokenizer)
    results = []
    for start in range(0, len(texts), batch_size):
        prompts = [build_prompt(text) for text in texts[start:start + batch_size]]
        encoded = tokenizer(prompts, padding=True, truncation=False, return_tensors="pt")
        input_lengths = encoded["attention_mask"].sum(dim=1).tolist()
        if any(length > max_input_tokens for length in input_lengths):
            raise ValueError("Generative prompt exceeds the fixed input budget; shorten the common prefix before inference.")
        generated = model.generate(
            **encoded, do_sample=False, num_beams=1, max_new_tokens=MAX_NEW_TOKENS,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
            use_cache=True, return_dict_in_generate=True, output_scores=True,
        )
        if not generated.scores:
            raise RuntimeError("Generation did not return a first-step score.")
        first_probabilities = torch.softmax(generated.scores[0].float(), dim=-1)
        decoded = tokenizer.batch_decode(generated.sequences, skip_special_tokens=True)
        for row, raw_output in enumerate(decoded):
            output_ids = generated.sequences[row, 1:].tolist()  # Exclude decoder start token.
            if tokenizer.eos_token_id in output_ids:
                output_ids = output_ids[:output_ids.index(tokenizer.eos_token_id) + 1]
            else:
                while output_ids and output_ids[-1] == tokenizer.pad_token_id:
                    output_ids.pop()
            first_token_id = output_ids[0] if output_ids else None
            code = parse_code(raw_output)
            # The likelihood is for the first code token. A noncanonical
            # tokenization cannot be assigned that emitted-token likelihood.
            canonical = code is not None and first_token_id == code_ids[code]
            valid = bool(canonical)
            score = float(first_probabilities[row, code_ids[code]]) if valid else 0.0
            results.append({
                "predicted_label": CODE_TO_LABEL[code] if valid else "invalid",
                "generated_code": code if valid else None,
                "valid_output": valid,
                "routing_score": score,
                "raw_output": raw_output,
                "raw_output_sha256": hashlib.sha256(raw_output.encode("utf-8")).hexdigest(),
                "first_token_id": first_token_id,
                "code_token_id": code_ids[code] if code is not None else None,
                "input_tokens": int(input_lengths[row]),
                "output_token_count": len(output_ids),  # Includes EOS, excludes decoder start/padding.
                "truncated": False,
                "parse_status": "valid" if valid else ("noncanonical_code_tokens" if code else "invalid_format"),
            })
    return results
