"""Review saved measurements without downloading models or complaint narratives."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAMES = {"tfidf_logistic": "TF-IDF + logistic", "embedding_logistic": "MiniLM + logistic", "flan_zero_shot": "FLAN-T5 zero-shot"}
COLORS = {"tfidf_logistic": "#bd5c2e", "embedding_logistic": "#176b87", "flan_zero_shot": "#78569b"}
LABEL_NAMES = {"checking_savings": "Checking / savings", "credit_card": "Credit card", "mortgage": "Mortgage", "debt_collection": "Debt collection", "student_loan": "Student loan", "invalid": "Invalid"}


def read_results(folder):
    folder = Path(folder)
    return {"folder": folder, "summary": pd.read_csv(folder / "summary.csv"),
            "timings": pd.read_csv(folder / "timings.csv"), "per_class": pd.read_csv(folder / "per_class.csv"),
            "curves": pd.read_csv(folder / "routing_curves.csv"), "inputs": pd.read_csv(folder / "input_manifest.csv"),
            "predictions": pd.read_json(folder / "test_predictions.jsonl", lines=True),
            "selection": json.loads((folder / "selection.json").read_text(encoding="utf-8")),
            "metadata": json.loads((folder / "run_metadata.json").read_text(encoding="utf-8")),
            "training": pd.read_json(folder / "training.json")}


def performance_table(results):
    test = results["summary"].query("split == 'test'").set_index("method")
    timing = results["timings"].query("split == 'test'").groupby("method").ms_per_case.median()
    return pd.DataFrame([{
        "Method": NAMES[method], "Accuracy": round(test.loc[method, "accuracy"], 3),
        "Macro F1": round(test.loc[method, "macro_f1"], 3),
        "Invalid outputs": int(test.loc[method, "invalid_count"]),
        "Median batch ms/case": round(timing[method], 2),
    } for method in NAMES])


def routing_table(results):
    test = results["summary"].query("split == 'test'").set_index("method")
    rows = []
    for method, name in NAMES.items():
        row = test.loc[method]
        threshold = results["selection"]["routing_policies"][method]["threshold"]
        accepted = int(row.routing_accepted)
        rows.append({"Method": name, "Validation threshold": "All review" if threshold is None else f"{threshold:.2f}",
                     "Automatic routes": accepted, "Human review": int(row.routing_reviewed),
                     "Coverage": f"{100 * row.routing_coverage:.1f}%", "Automatic errors": int(row.routing_errors),
                     "Error among automatic": f"{100 * row.routing_error_rate:.1f}%" if accepted else "Undefined",
                     "95% Wilson interval": f"{100 * row.routing_wilson95_low:.1f}%–{100 * row.routing_wilson95_high:.1f}%" if accepted else "Undefined"})
    return pd.DataFrame(rows)


def routing_by_class(results):
    rows = []
    for (method, label), group in results["predictions"].groupby(["method", "true_label"]):
        accepted = group[group.accepted]
        rows.append({"method": method, "label": label, "n": len(group), "accepted": len(accepted),
                     "reviewed": len(group) - len(accepted), "coverage": len(accepted) / len(group),
                     "automatic_errors": int((~accepted.correct).sum()),
                     "automatic_error_rate": float((~accepted.correct).mean()) if len(accepted) else None})
    return pd.DataFrame(rows)


def overview_figure(results):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    test = results["summary"].query("split == 'test'").set_index("method")
    timing = results["timings"].query("split == 'test'")
    methods = list(NAMES)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), constrained_layout=True)
    short_names = ["TF-IDF", "MiniLM", "FLAN-T5"]
    for index, method in enumerate(methods):
        f1 = test.loc[method, "macro_f1"]
        axes[0].bar(index, f1, color=COLORS[method], width=.6)
        axes[0].text(index, f1 + .02, f"{f1:.3f}", ha="center", fontweight="bold")
        times = timing[timing.method == method].ms_per_case.to_numpy()
        median = np.median(times)
        axes[1].bar(index, median, color=COLORS[method], width=.6, alpha=.8)
        axes[1].scatter(index + np.linspace(-.12, .12, len(times)), times, color="#183153", s=22, zorder=3)
        axes[1].text(index, times.max() * 1.35, f"{median:.2f}", ha="center", fontweight="bold")
        curve = results["curves"].query("method == @method and accepted > 0")
        axes[2].plot(100 * curve.coverage, 100 * curve.error_rate, color=COLORS[method], label=short_names[index], linewidth=2)
        row = test.loc[method]
        if row.routing_accepted > 0:
            axes[2].scatter(100 * row.routing_coverage, 100 * row.routing_error_rate, marker="D", s=65,
                            color=COLORS[method], edgecolor="#183153", zorder=4)
    axes[0].set(title="Held-out classification", ylabel="Macro F1 across five categories", ylim=(0, 1.04))
    axes[1].set(title="CPU batch processing", ylabel="Milliseconds per case · log scale", yscale="log")
    axes[1].set_ylim(top=timing.ms_per_case.max() * 2.5)
    axes[2].axhline(10, color="#697586", linestyle="--", linewidth=1)
    axes[2].set(title="Coverage versus routing error", xlabel="Automatically routed test cases (%)",
                ylabel="Error among automatic routes (%)", xlim=(-2, 102), ylim=(-2, 102))
    axes[2].legend(frameon=False, loc="upper left")
    for ax in axes[:2]:
        ax.set_xticks(range(3), short_names)
    for ax in axes:
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    fig.suptitle("Customer complaint routing on real CFPB narratives", fontsize=18, fontweight="bold", color="#183153")
    return fig


def confusion_figure(results):
    method = results["selection"]["selected_method"]
    predictions = results["predictions"].query("method == @method")
    labels = list(LABEL_NAMES)[:-1]
    columns = labels + ["invalid"]
    counts = pd.crosstab(predictions.true_label, predictions.predicted_label).reindex(index=labels, columns=columns, fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    ax.imshow(counts.to_numpy(), cmap="Blues", vmin=0)
    for y in range(len(labels)):
        for x in range(len(columns)):
            count = int(counts.iloc[y, x])
            ax.text(x, y, str(count), ha="center", va="center", color="white" if count > counts.to_numpy().max() / 2 else "#183153")
    ax.set_xticks(range(len(columns)), [LABEL_NAMES[l].replace(" / ", " /\n") for l in columns], rotation=25, ha="right")
    ax.set_yticks(range(len(labels)), [LABEL_NAMES[l] for l in labels])
    ax.set(xlabel="Predicted category", ylabel="Consumer-selected product category",
           title=f"Test confusion counts · validation-selected {NAMES[method]}")
    return fig


def save_report(folder, figure_dir=None):
    results = read_results(folder)
    target = Path(figure_dir) if figure_dir else Path(folder)
    target.mkdir(parents=True, exist_ok=True)
    for figure, filename in [(overview_figure(results), "routing_overview.png"), (confusion_figure(results), "selected_confusion.png")]:
        figure.savefig(target / filename, dpi=170, bbox_inches="tight")
        plt.close(figure)
    routing_by_class(results).to_csv(target / "routing_by_class.csv", index=False)
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results" / "reference_run")
    parser.add_argument("--figure-dir", type=Path)
    args = parser.parse_args()
    saved = save_report(args.results, args.figure_dir)
    print(performance_table(saved).to_string(index=False))
    print(routing_table(saved).to_string(index=False))
