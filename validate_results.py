"""Audit saved complaint-routing evidence without downloading data or models.

The calculations below are independent of experiment.py and metrics.py. This
checks published fingerprints and arithmetic, not the truth of a complaint or
the source-to-token transformation, which requires rebuilding the local data.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import re

ROOT = Path(__file__).resolve().parent
LABELS = ("checking_savings", "credit_card", "mortgage", "debt_collection", "student_loan")
METHODS = ("tfidf_logistic", "embedding_logistic", "flan_zero_shot")
CODE_TO_LABEL = dict(zip("ABCDE", LABELS))
PREDICTION_FIELDS = {
    "complaint_id", "method", "split", "true_label", "predicted_label", "routing_score",
    "valid_output", "accepted", "correct", "class_probabilities", "generated_code",
    "raw_output_sha256", "input_tokens", "output_token_count", "parse_status",
}
PREFIX_FIELDS = {
    "input_sha256", "prefix_dedup_sha256", "original_words", "retained_words",
    "prefix_shortened", "embedding_tokens", "generation_prompt_tokens",
}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare(actual, expected, name):
    if expected is None:
        require(actual is None or actual == "", f"{name}: expected undefined, found {actual!r}")
    elif isinstance(expected, bool):
        require(actual is expected or str(actual).lower() == str(expected).lower(), f"{name}: Boolean mismatch")
    elif isinstance(expected, (int, float)):
        require(actual is not None and actual != "", f"{name}: missing number")
        require(math.isfinite(float(actual)) and math.isclose(float(actual), expected, rel_tol=1e-9, abs_tol=1e-10), f"{name}: {actual!r} != {expected!r}")
    else:
        require(actual == expected, f"{name}: {actual!r} != {expected!r}")


def recompute_classification(records):
    n = len(records)
    require(n > 0, "Empty prediction group")
    per_class = []
    for label in LABELS:
        true_positive = sum(r["true_label"] == label and r["predicted_label"] == label for r in records)
        actual = sum(r["true_label"] == label for r in records)
        predicted = sum(r["predicted_label"] == label for r in records)
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / actual if actual else 0.0
        f1 = 2 * true_positive / (actual + predicted) if actual + predicted else 0.0
        per_class.append({"label": label, "precision": precision, "recall": recall, "f1": f1, "support": actual})
    invalid = sum(r["predicted_label"] == "invalid" for r in records)
    return {
        "n": n,
        "accuracy": sum(r["true_label"] == r["predicted_label"] for r in records) / n,
        "macro_f1": sum(r["f1"] for r in per_class) / len(LABELS),
        "valid_rate": (n - invalid) / n,
        "invalid_count": invalid,
    }, per_class


def recompute_routing(records, threshold):
    accepted = [r for r in records if threshold is not None and r["predicted_label"] in LABELS and r["routing_score"] >= threshold]
    count = len(accepted)
    errors = sum(r["predicted_label"] != r["true_label"] for r in accepted)
    low = high = error_rate = None
    if count:
        error_rate = errors / count
        z_squared = 1.959963984540054 ** 2
        denominator = 1 + z_squared / count
        center = (error_rate + z_squared / (2 * count)) / denominator
        radius = math.sqrt(z_squared * (error_rate * (1 - error_rate) / count + z_squared / (4 * count ** 2))) / denominator
        low, high = max(0.0, center - radius), min(1.0, center + radius)
    return {
        "n": len(records), "accepted": count, "reviewed": len(records) - count,
        "errors": errors, "coverage": count / len(records), "error_rate": error_rate,
        "wilson95_low": low, "wilson95_high": high,
    }


def recompute_policy(records, target_error, minimum):
    best = None
    for step in range(101):
        threshold = step / 100
        result = recompute_routing(records, threshold)
        if result["accepted"] >= minimum and result["errors"] <= target_error * result["accepted"] + 1e-12:
            if best is None or result["accepted"] > best["accepted"]:
                best = {"threshold": threshold, **result}
    if best is None:
        best = {"threshold": None, **recompute_routing(records, None)}
    return {**best, "target_error": target_error, "min_accepted": minimum, "eligible": best["threshold"] is not None}


def _check_predictions(records, inputs, policies, split, *, repeated=False):
    expected_keys = {(method, row["complaint_id"]) for method in METHODS for row in inputs.values() if row["split"] == split}
    if repeated:
        expected_keys = {(repeat, method, complaint_id) for repeat in range(3) for method, complaint_id in expected_keys}
    seen = set()
    for row in records:
        allowed_fields = PREDICTION_FIELDS | ({"repeat"} if repeated else set())
        require(set(row) <= allowed_fields, "Unexpected public prediction field; raw narratives or model text must not be included")
        key = (row["method"], row["complaint_id"])
        if repeated:
            key = (row["repeat"], *key)
        require(key not in seen, f"Duplicate prediction key {key}")
        seen.add(key)
        require(row["complaint_id"] in inputs, "Prediction references unknown input")
        source = inputs[row["complaint_id"]]
        require(row["split"] == split == source["split"], "Prediction split mismatch")
        require(row["true_label"] == source["label"], "Prediction reference label differs from manifest")
        require(row["predicted_label"] in LABELS + ("invalid",), "Unexpected prediction label")
        require(isinstance(row["routing_score"], (float, int)) and math.isfinite(row["routing_score"]) and 0 <= row["routing_score"] <= 1, "Routing score is not a finite [0,1] value")
        valid = row["predicted_label"] in LABELS
        require(row["valid_output"] is valid, "Validity does not match parsed label")
        require(row["correct"] is (row["predicted_label"] == row["true_label"]), "Saved correctness mismatch")
        threshold = policies[row["method"]]["threshold"]
        should_accept = valid and threshold is not None and row["routing_score"] >= threshold
        require(row["accepted"] is should_accept, "Routing flag differs from frozen policy")
        if row["method"] == "flan_zero_shot":
            require(set(row) == (allowed_fields - {"class_probabilities"}), "Generative prediction schema differs")
            require(re.fullmatch(r"[0-9a-f]{64}", row["raw_output_sha256"]) is not None, "Invalid output fingerprint")
            require(1 <= row["input_tokens"] <= 512 and 1 <= row["output_token_count"] <= 4, "Generation token counts outside protocol")
            if valid:
                require(CODE_TO_LABEL.get(row["generated_code"]) == row["predicted_label"], "Generated code-to-label mapping differs")
                require(row["parse_status"] == "valid", "Valid generation has invalid parse status")
            else:
                require(row["generated_code"] is None and row["routing_score"] == 0 and not row["accepted"], "Invalid output must have no code, score zero, and require review")
                require(row["parse_status"] in {"invalid_format", "noncanonical_code_tokens"}, "Unknown invalid parse reason")
        else:
            expected = {"complaint_id", "method", "split", "true_label", "predicted_label", "routing_score", "valid_output", "accepted", "correct", "class_probabilities"} | ({"repeat"} if repeated else set())
            require(set(row) == expected, "Classifier prediction schema differs")
            probabilities = row["class_probabilities"]
            require(set(probabilities) == set(LABELS), "Classifier class-value mapping incomplete")
            require(all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities.values()), "Invalid classifier probability")
            compare(sum(probabilities.values()), 1.0, "Class-probability sum")
            require(row["predicted_label"] == max(probabilities, key=probabilities.get), "Classifier label is not the probability argmax")
            compare(row["routing_score"], max(probabilities.values()), "Classifier routing score")
    require(seen == expected_keys, "Prediction coverage differs from every method × retained split case")


def validate(run_dir):
    run_dir = Path(run_dir)
    protocol = read_json(run_dir / "protocol.json")
    metadata = read_json(run_dir / "run_metadata.json")
    selection = read_json(run_dir / "selection.json")
    provenance = read_json(ROOT / "data" / "provenance.json")
    require(protocol["labels"] == list(LABELS) and protocol["methods"] == list(METHODS), "Task labels or methods differ")
    require(protocol["test_timing_repeats"] == 3 and protocol["threshold_grid"] == "0.00 to 1.00 inclusive, step 0.01", "Repeat or threshold protocol differs")
    require(protocol["target_validation_error"] == 0.1 and protocol["minimum_validation_accepted"] == 50, "Frozen policy constraints differ")
    for filename, expected_hash in metadata["source_hashes"].items():
        require(digest(ROOT / filename) == expected_hash, f"Source hash mismatch: {filename}")
    require(digest(run_dir / "protocol.json") == metadata["protocol_sha256"] == selection["protocol_sha256"], "Protocol fingerprint mismatch")
    require(digest(run_dir / "input_manifest.csv") == metadata["input_manifest_sha256"] == selection["input_manifest_sha256"], "Input fingerprint mismatch")
    require(digest(run_dir / "selection.json") == metadata["selection_sha256"], "Frozen selection fingerprint mismatch")
    require(digest(ROOT / "data" / "case_manifest.csv") == provenance["publication"]["manifest_sha256"], "Data manifest fingerprint mismatch")
    require(metadata["local_sample_sha256"] == provenance["publication"]["local_narrative_file_sha256"], "Recorded local sample identity differs from preparation provenance")
    require(selection["test_used_for_selection"] is False, "Selection is not marked validation-only")
    require(datetime.fromisoformat(metadata["started_utc"]) <= datetime.fromisoformat(selection["frozen_utc"]) <= datetime.fromisoformat(metadata["finished_utc"]), "Selection timestamp is outside the recorded run")
    source_rows = read_csv(ROOT / "data" / "case_manifest.csv")
    source = {row["complaint_id"]: row for row in source_rows}
    require(len(source) == len(source_rows) == 2000 == metadata["raw_sample_size"], "Source sample ID count differs")
    source_fields = set(provenance["publication"]["public_manifest_fields"])
    for row in source_rows:
        require(set(row) == source_fields, "Unexpected public source field")
        require(provenance["labels"]["mapping"][row["product"]] == row["label"], "Product-to-label mapping differs")
        window = provenance["selection"]["windows_and_per_class_quotas"][row["split"]]
        require(window["start"] <= row["date_received"] <= window["end"], "Source record outside its temporal window")
    for split, window in provenance["selection"]["windows_and_per_class_quotas"].items():
        for label in LABELS:
            require(sum(row["split"] == split and row["label"] == label for row in source_rows) == window["per_class"], "Source class quota mismatch")
    for field in ("normalized_text_sha256", "template_text_sha256"):
        require(len({row[field] for row in source_rows}) == len(source_rows), f"Duplicate prepared-data fingerprint: {field}")
    input_rows = read_csv(run_dir / "input_manifest.csv")
    inputs = {row["complaint_id"]: row for row in input_rows}
    excluded = read_csv(run_dir / "excluded_input_duplicates.csv")
    require(len(inputs) == len(input_rows) == metadata["retained_sample_size"], "Retained input count differs")
    require(len(excluded) == metadata["excluded_effective_input_duplicates"], "Prefix exclusion count differs")
    excluded_ids = {row["complaint_id"] for row in excluded}
    require(len(excluded_ids) == len(excluded) and not (set(inputs) & excluded_ids) and set(inputs) | excluded_ids == set(source), "Retained/excluded inputs do not partition source cases")
    require(len({row["prefix_dedup_sha256"] for row in input_rows}) == len(input_rows), "Identical effective prefixes remain")
    for row in input_rows:
        require(set(row) == source_fields | PREFIX_FIELDS, "Unexpected public input field; raw text must not be included")
        original = source[row["complaint_id"]]
        for field in source_fields:
            require(row[field] == original[field], f"Input/source manifest mismatch: {field}")
        for field in ("input_sha256", "prefix_dedup_sha256"):
            require(re.fullmatch(r"[0-9a-f]{64}", row[field]) is not None, "Malformed prefix fingerprint")
        require(0 < int(row["retained_words"]) <= min(int(row["original_words"]), protocol["common_max_words"]), "Word budget exceeded")
        require(int(row["embedding_tokens"]) <= protocol["embedding_max_tokens"] and int(row["generation_prompt_tokens"]) <= protocol["generation_max_tokens"], "Token budget exceeded")
        compare(row["prefix_shortened"], int(row["retained_words"]) < int(row["original_words"]), "Prefix shortening flag")
    for split in ("train", "validation", "test"):
        actual_counts = {label: sum(row["split"] == split and row["label"] == label for row in input_rows) for label in LABELS}
        require(actual_counts == metadata["split_counts"][split], "Retained split count mismatch")
        require(all(actual_counts.values()), "A task class is missing from a retained split")
    require(max(r["date_received"] for r in input_rows if r["split"] == "train") < min(r["date_received"] for r in input_rows if r["split"] == "validation"), "Training and validation dates overlap")
    require(max(r["date_received"] for r in input_rows if r["split"] == "validation") < min(r["date_received"] for r in input_rows if r["split"] == "test"), "Validation and test dates overlap")
    policies = selection["routing_policies"]
    require(set(policies) == set(METHODS), "Frozen policies do not cover all methods")
    validation = read_jsonl(run_dir / "validation_predictions.jsonl")
    test = read_jsonl(run_dir / "test_predictions.jsonl")
    repeated = read_jsonl(run_dir / "test_repeat_predictions.jsonl")
    _check_predictions(validation, inputs, policies, "validation")
    _check_predictions(test, inputs, policies, "test")
    _check_predictions(repeated, inputs, policies, "test", repeated=True)
    by_group = {(split, method): [r for r in rows if r["method"] == method] for split, rows in (("validation", validation), ("test", test)) for method in METHODS}
    summary = read_csv(run_dir / "summary.csv")
    require(len(summary) == 6 and {(r["split"], r["method"]) for r in summary} == set(by_group), "Summary group coverage differs")
    for row in summary:
        group = by_group[(row["split"], row["method"])]
        classification, _ = recompute_classification(group)
        routing = recompute_routing(group, policies[row["method"]]["threshold"])
        for key, expected in {**classification, **{f"routing_{k}": v for k, v in routing.items()}}.items():
            compare(row[key], expected, f"Summary {row['method']} {row['split']} {key}")
    for method in METHODS:
        expected_policy = recompute_policy(by_group[("validation", method)], protocol["target_validation_error"], protocol["minimum_validation_accepted"])
        require(set(policies[method]) == set(expected_policy), "Frozen threshold policy schema differs")
        for key, expected in expected_policy.items():
            compare(policies[method][key], expected, f"Validation policy {method} {key}")
    timings = read_csv(run_dir / "timings.csv")
    timing_keys = {(r["split"], r["method"], int(r["repeat"])) for r in timings}
    require(len(timings) == 12 and timing_keys == {(s, m, repeat) for s in ("validation", "test") for m in METHODS for repeat in (range(3) if s == "test" else range(1))}, "Timing records do not cover all planned runs")
    for row in timings:
        n = len(by_group[(row["split"], row["method"])])
        compare(row["n"], n, "Timing sample count")
        require(math.isfinite(float(row["seconds"])) and float(row["seconds"]) > 0, "Timing must be positive and finite")
        compare(row["ms_per_case"], float(row["seconds"]) * 1000 / n, "Amortized timing")
    random_order = random.Random(protocol["seed"])
    for repeat in range(3):
        order = list(METHODS)
        random_order.shuffle(order)
        for index, method in enumerate(order):
            record = next(r for r in timings if r["split"] == "test" and r["method"] == method and int(r["repeat"]) == repeat)
            compare(record["order_within_repeat"], index, "Shuffled timing order")
    frozen_metrics = selection["validation_metrics"]
    require(len(frozen_metrics) == 3 and {r["method"] for r in frozen_metrics} == set(METHODS), "Validation selection records differ")
    for row in frozen_metrics:
        computed, _ = recompute_classification(by_group[("validation", row["method"])])
        compare(row["macro_f1"], computed["macro_f1"], "Selection macro F1")
        elapsed = next(float(t["seconds"]) for t in timings if t["split"] == "validation" and t["method"] == row["method"])
        compare(row["processing_seconds"], elapsed, "Selection timing tie-breaker")
    winner = sorted(frozen_metrics, key=lambda r: (-r["macro_f1"], r["processing_seconds"], r["method"]))[0]["method"]
    require(selection["selected_method"] == winner, "Frozen winner does not follow validation selection rule")
    per_class = read_csv(run_dir / "per_class.csv")
    require(len(per_class) == 15 and {(r["method"], r["label"]) for r in per_class} == {(m, label) for m in METHODS for label in LABELS}, "Per-class coverage differs")
    for method in METHODS:
        _, expected_rows = recompute_classification(by_group[("test", method)])
        for expected in expected_rows:
            row = next(r for r in per_class if r["method"] == method and r["label"] == expected["label"])
            require(row["split"] == "test", "Per-class metric split differs")
            for key, value in expected.items():
                compare(row[key], value, f"Per-class {method} {key}")
    curves = read_csv(run_dir / "routing_curves.csv")
    require(len(curves) == 303 and {(r["method"], float(r["threshold"])) for r in curves} == {(m, step / 100) for m in METHODS for step in range(101)}, "Routing curve grid differs")
    for row in curves:
        require(row["split"] == "test", "Routing curve split differs")
        for key, expected in recompute_routing(by_group[("test", row["method"])], float(row["threshold"])).items():
            compare(row[key], expected, f"Routing curve {row['method']} {key}")
    repeat_map = {(r["repeat"], r["method"], r["complaint_id"]): r for r in repeated}
    for row in test:
        same = {k: v for k, v in repeat_map[(0, row["method"], row["complaint_id"])].items() if k != "repeat"}
        require(row == same, "Reference test prediction differs from repeat zero")
    checks = read_json(run_dir / "repeat_checks.json")
    require(len(checks) == 6 and {(r["method"], r["repeat"]) for r in checks} == {(m, r) for m in METHODS for r in (1, 2)}, "Repeat-check coverage differs")
    repeat_label_differences = repeat_routing_differences = 0
    for row in checks:
        reference = by_group[("test", row["method"])]
        comparisons = [(r, repeat_map[(row["repeat"], row["method"], r["complaint_id"])]) for r in reference]
        differences = sum(a["predicted_label"] != b["predicted_label"] for a, b in comparisons)
        score_difference = max(abs(a["routing_score"] - b["routing_score"]) for a, b in comparisons)
        compare(row["label_differences"], differences, "Repeated-label comparison")
        compare(row["max_score_difference"], score_difference, "Repeated-score comparison")
        repeat_label_differences += differences
        repeat_routing_differences += sum(a["accepted"] != b["accepted"] for a, b in comparisons)
    training = read_json(run_dir / "training.json")
    require(len(training) == 3 and {r["method"] for r in training} == set(METHODS), "Training records incomplete")
    n_train = sum(r["split"] == "train" for r in input_rows)
    for row in training:
        require(row["fitted_on_target_labels"] is (row["method"] != "flan_zero_shot"), "Target-label fitting flag differs")
        compare(row["training_examples"], n_train if row["fitted_on_target_labels"] else 0, "Training example count")
        require(math.isfinite(row["seconds"]) and row["seconds"] >= 0, "Invalid training duration")
    return {
        "status": "passed", "source_cases": len(source), "retained_cases": len(inputs),
        "validation_cases": len(by_group[("validation", METHODS[0])]),
        "test_cases": len(by_group[("test", METHODS[0])]),
        "methods": len(METHODS), "validation_predictions": len(validation),
        "test_reference_predictions": len(test), "all_test_repeat_predictions": len(repeated),
        "selected_method": winner, "source_hashes_verified": len(metadata["source_hashes"]),
        "repeat_label_differences": repeat_label_differences, "repeat_routing_differences": repeat_routing_differences,
        "invalid_outputs_automatically_routed": 0,
        "public_prediction_and_input_fields_checked": True,
        "scope": "Independent counts, F1, Wilson intervals, threshold search, frozen selection, all repeated predictions, field allowlists and recorded fingerprints. Does not re-download narratives, re-tokenize inputs, execute models, verify complaint allegations, or establish calibrated probabilities.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", type=Path, default=ROOT / "results" / "reference_run")
    parser.add_argument("--write", action="store_true", help="Save validation.json inside the selected run.")
    args = parser.parse_args()
    result = validate(args.run_dir)
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        (args.run_dir / "validation.json").write_text(output, encoding="utf-8")
    print(output, end="")
