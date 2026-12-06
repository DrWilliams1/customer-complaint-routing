"""Classification and selective-routing metrics with explicit abstention handling.

Scores are method-specific ranking signals, not assumed calibrated probabilities.
Threshold selection consumes validation labels only; callers must freeze the returned
threshold before using held-out test labels to report routing performance.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

LABELS = ["checking_savings", "credit_card", "mortgage", "debt_collection", "student_loan"]
INVALID = "invalid"


def _labels(y_true: Sequence[str], y_pred: Sequence[str]):
    actual, predicted = list(y_true), list(y_pred)
    if not actual:
        raise ValueError("Metrics require at least one labeled example.")
    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted label counts differ.")
    if any(value not in LABELS for value in actual):
        raise ValueError("Actual labels must be one of the five declared task labels.")
    if any(value not in LABELS + [INVALID] for value in predicted):
        raise ValueError("Unexpected predicted label; malformed model output must map to 'invalid'.")
    return actual, predicted


def _inputs(y_true, y_pred, scores):
    actual, predicted = _labels(y_true, y_pred)
    scores = [float(score) for score in scores]
    if len(scores) != len(actual):
        raise ValueError("Score count differs from the label count.")
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores):
        raise ValueError("Routing scores must be finite values between zero and one.")
    return actual, predicted, scores


def classification_metrics(y_true, y_pred):
    actual, predicted = _labels(y_true, y_pred)
    invalid_count = predicted.count(INVALID)
    return {
        "n": len(actual),
        "accuracy": float(accuracy_score(actual, predicted)),
        # All task labels stay in the macro average. Invalid output is a false
        # negative for its actual class, never silently converted into a class.
        "macro_f1": float(f1_score(actual, predicted, labels=LABELS, average="macro", zero_division=0)),
        "valid_rate": (len(actual) - invalid_count) / len(actual),
        "invalid_count": invalid_count,
    }


def per_class_metrics(y_true, y_pred):
    actual, predicted = _labels(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=LABELS, zero_division=0,
    )
    return [
        {"label": label, "precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
        for label, p, r, f, s in zip(LABELS, precision, recall, f1, support)
    ]


def _wilson(errors, accepted):
    """Two-sided 95% Wilson interval for error among accepted examples.

    This descriptive binomial interval does not account for template dependence,
    threshold search, sampling quotas, or a changed production distribution.
    """
    if accepted == 0:
        return None, None
    z = 1.959963984540054
    proportion = errors / accepted
    denominator = 1 + z * z / accepted
    center = (proportion + z * z / (2 * accepted)) / denominator
    radius = z * math.sqrt(proportion * (1 - proportion) / accepted + z * z / (4 * accepted * accepted)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def _routing(actual, predicted, scores, threshold):
    if threshold is not None:
        threshold = float(threshold)
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Threshold must be None or a finite value between zero and one.")
    # Even threshold zero must never accept malformed generative output.
    accepted_mask = [
        threshold is not None and prediction != INVALID and score >= threshold
        for prediction, score in zip(predicted, scores)
    ]
    accepted = sum(accepted_mask)
    errors = sum(keep and prediction != truth for keep, prediction, truth in zip(accepted_mask, predicted, actual))
    low, high = _wilson(errors, accepted)
    return {
        "n": len(actual), "accepted": accepted, "reviewed": len(actual) - accepted,
        "errors": errors, "coverage": accepted / len(actual),
        "error_rate": errors / accepted if accepted else None,
        "wilson95_low": low, "wilson95_high": high,
    }


def routing_metrics(y_true, y_pred, scores, threshold):
    actual, predicted, scores = _inputs(y_true, y_pred, scores)
    return _routing(actual, predicted, scores, threshold)


def routing_curve(y_true, y_pred, scores):
    actual, predicted, scores = _inputs(y_true, y_pred, scores)
    return [
        {"threshold": step / 100, **_routing(actual, predicted, scores, step / 100)}
        for step in range(101)
    ]


def select_threshold(y_true, y_pred, scores, target_error=0.10, min_accepted=50):
    """Choose maximum validation coverage on the frozen 0.00..1.00 grid.

    Eligible choices need at least ``min_accepted`` predictions and observed
    validation error <= ``target_error``. Ties retain the lowest threshold.
    No eligible choice means all cases require review, with undefined error.
    This rule does not guarantee the same error on test or production data.
    """
    if not math.isfinite(target_error) or not 0 <= target_error <= 1:
        raise ValueError("Target error must lie between zero and one.")
    if not isinstance(min_accepted, int) or isinstance(min_accepted, bool) or min_accepted < 1:
        raise ValueError("Minimum accepted support must be a positive integer.")
    actual, predicted, scores = _inputs(y_true, y_pred, scores)
    best = None
    for step in range(101):
        threshold = step / 100
        result = _routing(actual, predicted, scores, threshold)
        eligible = result["accepted"] >= min_accepted and result["errors"] <= target_error * result["accepted"] + 1e-12
        if eligible and (best is None or result["accepted"] > best["accepted"]):
            best = {"threshold": threshold, **result}
    if best is None:
        best = {"threshold": None, **_routing(actual, predicted, scores, None)}
    return {
        **best,
        "target_error": float(target_error),
        "min_accepted": min_accepted,
        "eligible": best["threshold"] is not None,
    }
