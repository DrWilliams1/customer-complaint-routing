"""Reproducible comparison of three complaint-routing systems on real CFPB text."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import time

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits, threadpool_info
from transformers import AutoModel, AutoTokenizer

from generation import build_prompt, load_generator, predict_generative
from metrics import LABELS, classification_metrics, per_class_metrics, routing_curve, routing_metrics, select_threshold

ROOT = Path(__file__).resolve().parent
METHODS = ("tfidf_logistic", "embedding_logistic", "flan_zero_shot")
PROTOCOL = {
    "seed": 42, "methods": list(METHODS), "labels": list(LABELS),
    "common_max_words": 200, "embedding_max_tokens": 256, "generation_max_tokens": 512,
    "embedding_batch_size": 16, "generation_batch_size": 8, "torch_threads": 2,
    "test_timing_repeats": 3, "target_validation_error": 0.10, "minimum_validation_accepted": 50,
    "threshold_grid": "0.00 to 1.00 inclusive, step 0.01",
    "selection_rule": "Highest validation macro F1; ties: lower validation processing seconds, then method name.",
    "tfidf": {"ngram_range": [1, 2], "min_df": 2, "max_features": 20000, "sublinear_tf": True},
    "logistic": {"C": 1.0, "solver": "lbfgs", "max_iter": 2000, "random_state": 42},
    "common_prefix_rule": "Longest prefix of at most 200 whitespace words fitting both the 256-token embedding input and 512-token generative prompt; identical complaint prefix for all methods.",
    "prefix_duplicate_rule": "Conflicting-label identical prefixes: exclude entire group. Other identical prefixes: keep earliest date, then smallest complaint ID; no refill.",
    "test_policy": "Evaluate all three prespecified methods; do not change models, prompts, or thresholds from test outcomes.",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def jsonl_write(path, rows):
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows), encoding="utf-8")


def load_embedding_model():
    manifest = json.loads((ROOT / "embedding_model_manifest.json").read_text(encoding="utf-8"))
    source = os.environ.get("COMPLAINT_EMBEDDING_MODEL_PATH")
    if source is None:
        source = snapshot_download(manifest["repository"], revision=manifest["revision"], allow_patterns=list(manifest["files"]))
    for name, expected in manifest["files"].items():
        if sha256(Path(source) / name) != expected:
            raise ValueError(f"Embedding snapshot differs from pinned source: {name}")
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = AutoModel.from_pretrained(source, local_files_only=True, use_safetensors=True,
                                      dtype=torch.float32, attn_implementation="eager").cpu().eval()
    return model, tokenizer


def common_inputs(rows, embedding_tokenizer, generation_tokenizer, output_dir):
    """Prepare identical bounded text, then remove duplicate effective inputs before fitting."""
    prepared = []
    for row in rows:
        words = row["text"].split()
        low, high = 0, min(len(words), PROTOCOL["common_max_words"])
        while low < high:
            mid = (low + high + 1) // 2
            text = " ".join(words[:mid])
            fits = (len(embedding_tokenizer.encode(text, verbose=False)) <= PROTOCOL["embedding_max_tokens"]
                    and len(generation_tokenizer.encode(build_prompt(text), verbose=False)) <= PROTOCOL["generation_max_tokens"])
            if fits:
                low = mid
            else:
                high = mid - 1
        if low == 0:
            raise ValueError("A complaint could not fit the common input budget.")
        prefix = " ".join(words[:low])
        prepared.append({**row, "input_text": prefix,
                         "input_sha256": hashlib.sha256(prefix.encode("utf-8")).hexdigest(),
                         "prefix_dedup_sha256": hashlib.sha256(prefix.lower().encode("utf-8")).hexdigest(),
                         "original_words": len(words), "retained_words": low, "prefix_shortened": low < len(words),
                         "embedding_tokens": len(embedding_tokenizer.encode(prefix)),
                         "generation_prompt_tokens": len(generation_tokenizer.encode(build_prompt(prefix)))})
    groups = defaultdict(list)
    for row in prepared:
        groups[row["prefix_dedup_sha256"]].append(row)
    kept, excluded = [], []
    for group in groups.values():
        group.sort(key=lambda r: (r["date_received"], str(r["complaint_id"])))
        conflict = len({r["label"] for r in group}) > 1
        if not conflict:
            kept.append(group[0])
        for row in group if conflict else group[1:]:
            excluded.append({"complaint_id": str(row["complaint_id"]), "split": row["split"],
                             "reason": "conflicting_label_prefix" if conflict else "duplicate_prefix",
                             "prefix_dedup_sha256": row["prefix_dedup_sha256"]})
    # Stable shuffled order prevents class grouping from defining padded batches.
    kept.sort(key=lambda r: hashlib.sha256(f"{PROTOCOL['seed']}:{r['complaint_id']}".encode()).hexdigest())
    public = [{k: v for k, v in row.items() if k not in {"text", "input_text"}} for row in kept]
    pd.DataFrame(public).to_csv(output_dir / "input_manifest.csv", index=False)
    pd.DataFrame(excluded, columns=["complaint_id", "split", "reason", "prefix_dedup_sha256"]).to_csv(output_dir / "excluded_input_duplicates.csv", index=False)
    assert len({r["prefix_dedup_sha256"] for r in kept}) == len(kept)
    return kept


@torch.inference_mode()
def embeddings(texts, model, tokenizer):
    blocks = []
    batch_size = PROTOCOL["embedding_batch_size"]
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(texts[start:start + batch_size], padding=True, truncation=False, return_tensors="pt")
        if encoded["input_ids"].shape[1] > PROTOCOL["embedding_max_tokens"]:
            raise ValueError("Embedding input exceeds the common-prefix budget.")
        hidden = model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1e-9)
        blocks.append(torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy())
    return np.concatenate(blocks, axis=0)


def class_predictions(probabilities, classes):
    # Select labels by their actual class value, never by presumed score order.
    return [{"predicted_label": str(classes[int(p.argmax())]), "routing_score": float(p.max()),
             "valid_output": True, "class_probabilities": {str(c): float(v) for c, v in zip(classes, p)}}
            for p in probabilities]


def public_predictions(method, split, cases, outputs, threshold):
    records = []
    for case, result in zip(cases, outputs, strict=True):
        valid = result["predicted_label"] in LABELS and result["valid_output"]
        accepted = valid and threshold is not None and result["routing_score"] >= threshold
        record = {"complaint_id": str(case["complaint_id"]), "method": method, "split": split,
                  "true_label": case["label"], "predicted_label": result["predicted_label"],
                  "routing_score": float(result["routing_score"]), "valid_output": valid,
                  "accepted": accepted, "correct": result["predicted_label"] == case["label"]}
        for key in ["class_probabilities", "generated_code", "raw_output_sha256", "input_tokens", "output_token_count", "parse_status"]:
            if key in result:
                record[key] = result[key]
        # Raw narrative and raw generated text are deliberately absent.
        records.append(record)
    return records


def runtime_environment():
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next((x.split(":", 1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")), cpu)
    packages = ["torch", "transformers", "huggingface-hub", "tokenizers", "safetensors", "scikit-learn", "numpy", "scipy", "pandas"]
    return {"python": platform.python_version(), "platform": platform.platform(), "cpu": cpu,
            "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
            "versions": {p: importlib.metadata.version(p) for p in packages}, "device": "cpu", "dtype": "float32",
            "attention": "eager", "shared_host": True, "timer": "time.perf_counter",
            "threadpools": [{k: p.get(k) for k in ["user_api", "internal_api", "num_threads", "version"]} for p in threadpool_info()],
            "timing_scope": "In-memory input string through vectorization/tokenization, inference and parsing. Excludes model loading, common-prefix preparation, network, disk, and service overhead. Batch elapsed/n is amortized processing time, not request latency."}


@threadpool_limits.wrap(limits=2)
def run(output_dir, data_path=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    data_path = Path(data_path) if data_path else ROOT / ".cache" / "complaints.jsonl"
    if not data_path.is_file():
        raise FileNotFoundError("Run python prepare_data.py first to reconstruct the local real-data sample.")
    torch.set_num_threads(PROTOCOL["torch_threads"])
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        if torch.get_num_interop_threads() != 1:
            raise RuntimeError("Restart Python to establish one interop thread.")
    torch.manual_seed(PROTOCOL["seed"])
    rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines()]
    manifest = pd.read_csv(ROOT / "data" / "case_manifest.csv", dtype=str).set_index("complaint_id")
    if len(rows) != len(manifest) or {str(r["complaint_id"]) for r in rows} != set(manifest.index):
        raise ValueError("Local sample IDs differ from the published real-data manifest.")
    for row in rows:
        row["complaint_id"] = str(row["complaint_id"])
        if row["label"] not in LABELS:
            raise ValueError("Unexpected category in prepared sample.")
        expected = manifest.loc[row["complaint_id"]]
        for key in ["date_received", "product", "label", "split"]:
            if str(row[key]) != expected[key]:
                raise ValueError(f"Local sample metadata differs from manifest: {key}")
        if hashlib.sha256(row["text"].encode("utf-8")).hexdigest() != expected["text_sha256"]:
            raise ValueError("Local narrative differs from the published content fingerprint.")
    json_write(output_dir / "protocol.json", PROTOCOL)
    started_utc = datetime.now(timezone.utc).isoformat()
    print("Loading and verifying pinned local models...", flush=True)
    embedding_model, embedding_tokenizer = load_embedding_model()
    generator, generation_tokenizer = load_generator()
    cases = common_inputs(rows, embedding_tokenizer, generation_tokenizer, output_dir)
    split_cases = {split: [r for r in cases if r["split"] == split] for split in ["train", "validation", "test"]}
    if not all(split_cases.values()):
        raise ValueError("All chronological splits must contain records.")
    for split, selected in split_cases.items():
        assert set(c["label"] for c in selected) == set(LABELS)
    assert max(r["date_received"] for r in split_cases["train"]) < min(r["date_received"] for r in split_cases["validation"])
    assert max(r["date_received"] for r in split_cases["validation"]) < min(r["date_received"] for r in split_cases["test"])
    input_hash = sha256(output_dir / "input_manifest.csv")
    sources = ["experiment.py", "generation.py", "metrics.py", "prepare_data.py", "embedding_model_manifest.json", "generation_model_manifest.json", "data/case_manifest.csv", "data/provenance.json"]
    metadata = {"started_utc": started_utc, "environment": runtime_environment(),
                "protocol_sha256": sha256(output_dir / "protocol.json"), "input_manifest_sha256": input_hash,
                "local_sample_sha256": sha256(data_path), "source_hashes": {p: sha256(ROOT / p) for p in sources},
                "split_counts": {s: {label: sum(c["label"] == label for c in cs) for label in LABELS} for s, cs in split_cases.items()},
                "raw_sample_size": len(rows), "retained_sample_size": len(cases),
                "excluded_effective_input_duplicates": len(rows) - len(cases)}
    json_write(output_dir / "run_metadata.json", metadata)
    train = split_cases["train"]
    train_texts, train_labels = [r["input_text"] for r in train], [r["label"] for r in train]
    training = []
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
    started = time.perf_counter()
    features = vectorizer.fit_transform(train_texts)
    word_classifier = LogisticRegression(**PROTOCOL["logistic"]).fit(features, train_labels)
    training.append({"method": "tfidf_logistic", "seconds": time.perf_counter() - started,
                     "training_examples": len(train), "feature_dimensions": features.shape[1], "fitted_on_target_labels": True})
    print("Word baseline fitted; embedding training complaints...", flush=True)
    started = time.perf_counter()
    train_embeddings = embeddings(train_texts, embedding_model, embedding_tokenizer)
    embedding_classifier = LogisticRegression(**PROTOCOL["logistic"]).fit(train_embeddings, train_labels)
    training.append({"method": "embedding_logistic", "seconds": time.perf_counter() - started,
                     "training_examples": len(train), "feature_dimensions": train_embeddings.shape[1], "fitted_on_target_labels": True})
    training.append({"method": "flan_zero_shot", "seconds": 0.0, "training_examples": 0,
                     "feature_dimensions": None, "fitted_on_target_labels": False})
    json_write(output_dir / "training.json", training)

    def predict(method, texts):
        if method == "tfidf_logistic":
            return class_predictions(word_classifier.predict_proba(vectorizer.transform(texts)), word_classifier.classes_)
        if method == "embedding_logistic":
            feature_matrix = embeddings(texts, embedding_model, embedding_tokenizer)
            return class_predictions(embedding_classifier.predict_proba(feature_matrix), embedding_classifier.classes_)
        return predict_generative(texts, generator, generation_tokenizer,
                                  batch_size=PROTOCOL["generation_batch_size"], max_input_tokens=PROTOCOL["generation_max_tokens"])

    # Warm each complete inference path on training text, outside measurements.
    for method in METHODS:
        predict(method, train_texts[:16])
    timings, summaries, per_class, curves, records = [], [], [], [], []
    policies, validation_scores = {}, []
    validation = split_cases["validation"]
    y_val = [r["label"] for r in validation]
    for method in METHODS:
        print(f"Validation: {method}", flush=True)
        started = time.perf_counter()
        predictions = predict(method, [r["input_text"] for r in validation])
        elapsed = time.perf_counter() - started
        predicted = [r["predicted_label"] for r in predictions]
        scores = [r["routing_score"] for r in predictions]
        policy = select_threshold(y_val, predicted, scores, target_error=PROTOCOL["target_validation_error"], min_accepted=PROTOCOL["minimum_validation_accepted"])
        policies[method] = policy
        classification = classification_metrics(y_val, predicted)
        validation_scores.append({"method": method, "macro_f1": classification["macro_f1"], "processing_seconds": elapsed})
        timings.append({"method": method, "split": "validation", "repeat": 0, "n": len(validation), "seconds": elapsed, "ms_per_case": 1000 * elapsed / len(validation)})
        records.extend(public_predictions(method, "validation", validation, predictions, policy["threshold"]))
        summaries.append({"method": method, "split": "validation", **classification,
                          **{f"routing_{k}": v for k, v in routing_metrics(y_val, predicted, scores, policy["threshold"]).items()}})
    winner = sorted(validation_scores, key=lambda r: (-r["macro_f1"], r["processing_seconds"], r["method"]))[0]["method"]
    selection = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "selected_method": winner,
                 "rule": PROTOCOL["selection_rule"], "validation_metrics": validation_scores,
                 "routing_policies": policies, "test_used_for_selection": False,
                 "protocol_sha256": metadata["protocol_sha256"], "input_manifest_sha256": input_hash}
    json_write(output_dir / "selection.json", selection)
    jsonl_write(output_dir / "validation_predictions.jsonl", records)
    print(f"Validation selection frozen: {winner}. Starting held-out test comparison.", flush=True)
    test = split_cases["test"]
    y_test = [r["label"] for r in test]
    test_texts = [r["input_text"] for r in test]
    reference_predictions, repeat_checks, repeat_records = {}, [], []
    rng = random.Random(PROTOCOL["seed"])
    for repeat in range(PROTOCOL["test_timing_repeats"]):
        order = list(METHODS)
        rng.shuffle(order)
        for order_index, method in enumerate(order):
            print(f"Test repeat {repeat + 1}: {method}", flush=True)
            started = time.perf_counter()
            outputs = predict(method, test_texts)
            elapsed = time.perf_counter() - started
            timings.append({"method": method, "split": "test", "repeat": repeat, "order_within_repeat": order_index,
                            "n": len(test), "seconds": elapsed, "ms_per_case": 1000 * elapsed / len(test)})
            repeat_records.extend({"repeat": repeat, **record} for record in public_predictions(
                method, "test", test, outputs, policies[method]["threshold"]))
            if repeat == 0:
                reference_predictions[method] = outputs
            else:
                reference = reference_predictions[method]
                differences = sum(a["predicted_label"] != b["predicted_label"] for a, b in zip(reference, outputs, strict=True))
                score_difference = max(abs(a["routing_score"] - b["routing_score"]) for a, b in zip(reference, outputs, strict=True))
                repeat_checks.append({"method": method, "repeat": repeat, "label_differences": differences, "max_score_difference": score_difference})
    test_records = []
    for method, outputs in reference_predictions.items():
        predicted, scores = [r["predicted_label"] for r in outputs], [r["routing_score"] for r in outputs]
        test_records.extend(public_predictions(method, "test", test, outputs, policies[method]["threshold"]))
        summaries.append({"method": method, "split": "test", **classification_metrics(y_test, predicted),
                          **{f"routing_{k}": v for k, v in routing_metrics(y_test, predicted, scores, policies[method]["threshold"]).items()}})
        per_class.extend({"method": method, "split": "test", **row} for row in per_class_metrics(y_test, predicted))
        curves.extend({"method": method, "split": "test", **row} for row in routing_curve(y_test, predicted, scores))
    jsonl_write(output_dir / "test_predictions.jsonl", test_records)
    jsonl_write(output_dir / "test_repeat_predictions.jsonl", repeat_records)
    pd.DataFrame(summaries).to_csv(output_dir / "summary.csv", index=False)
    pd.DataFrame(timings).to_csv(output_dir / "timings.csv", index=False)
    pd.DataFrame(per_class).to_csv(output_dir / "per_class.csv", index=False)
    pd.DataFrame(curves).to_csv(output_dir / "routing_curves.csv", index=False)
    json_write(output_dir / "repeat_checks.json", repeat_checks)
    metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["selection_sha256"] = sha256(output_dir / "selection.json")
    json_write(output_dir / "run_metadata.json", metadata)
    print(pd.DataFrame(summaries).to_string(index=False))
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ"))
    parser.add_argument("--data", type=Path, default=ROOT / ".cache" / "complaints.jsonl")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.output, args.data)
