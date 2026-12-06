"""Reconstruct a small chronological routing workload from the official CFPB archive.

Narrative text stays in .cache/ (ignored by Git). Public data files contain IDs,
source categories, split membership and hashes, never complaint narratives.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import unicodedata
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
SOURCE_URL = "https://files.consumerfinance.gov/f/documents/CCDB_Export_6_April_2024_through_July_2024.zip"
SOURCE_SHA256 = "c8a6fb0d98287958e2c19b47e1a4211c4e43225d27123a3ca08d730a2b4ae0a5"
SOURCE_BYTES = 77_142_558
CSV_NAME = "CCDB_Export_6_April_2024_through_July_2024.csv"
ARCHIVE_PAGE = "https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/"
SEED = "20261206"
CLASS_MAP = {
    "Checking or savings account": "checking_savings",
    "Credit card": "credit_card",
    "Mortgage": "mortgage",
    "Debt collection": "debt_collection",
    "Student loan": "student_loan",
}
WINDOWS = {
    "train": ("2024-04-01", "2024-05-31", 250),
    "validation": ("2024-06-01", "2024-06-30", 75),
    "test": ("2024-07-01", "2024-07-31", 75),
}
MIN_WHITESPACE_WORDS = 20
SHINGLE_WORDS = 5
NEAR_DUPLICATE_JACCARD = 0.85


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def digest_text(value: str) -> str:
    return digest_bytes(value.encode("utf-8"))


def digest_file(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def normalise_exact(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def template_tokens(text: str) -> list[str]:
    value = normalise_exact(text)
    value = re.sub(r"\bx{2,}\b", "redactedtoken", value)
    value = re.sub(r"\d+", "numbertoken", value)
    return re.findall(r"[a-z]+", value)


def template_key(text: str) -> str:
    return digest_text(" ".join(template_tokens(text)))


def shingles(text: str) -> set[str]:
    tokens = template_tokens(text)
    return {" ".join(tokens[i:i + SHINGLE_WORDS]) for i in range(len(tokens) - SHINGLE_WORDS + 1)}


def rank(row: dict) -> str:
    return digest_text(SEED + "|" + row["complaint_id"])


def split_for(date: str) -> str | None:
    return next((split for split, (start, stop, _) in WINDOWS.items() if start <= date <= stop), None)


def obtain_archive(path: Path) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "customer-complaint-routing-research/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as handle:
            while block := response.read(1024 * 1024):
                handle.write(block)
        partial.replace(path)
    if path.stat().st_size != SOURCE_BYTES or digest_file(path) != SOURCE_SHA256:
        raise ValueError("The downloaded archive differs from the pinned source. Do not silently substitute another release.")


def remove_duplicate_groups(rows: list[dict], key_name: str) -> tuple[list[dict], dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[row[key_name]].append(row)
    kept, duplicate_removed, conflict_removed, conflict_groups = [], 0, 0, 0
    for group in groups.values():
        if len({row["product"] for row in group}) > 1:
            conflict_groups += 1
            conflict_removed += len(group)
            continue
        group.sort(key=lambda row: (row["date_received"], int(row["complaint_id"])))
        kept.append(group[0])
        duplicate_removed += len(group) - 1
    return kept, {"groups": len(groups), "same_product_duplicate_rows_removed": duplicate_removed,
                  "conflicting_product_groups_removed": conflict_groups, "conflicting_product_rows_removed": conflict_removed,
                  "rows_retained": len(kept)}


def prepare(cache_dir: Path, output_dir: Path) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / "cfpb_apr_jul_2024.zip"
    obtain_archive(archive)
    rows, archive_rows, nonempty, all_products = [], 0, 0, Counter()
    with zipfile.ZipFile(archive) as zipped:
        if zipped.namelist() != [CSV_NAME]:
            raise ValueError("Unexpected archive members")
        with zipped.open(CSV_NAME) as raw:
            for source in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")):
                archive_rows += 1
                product = source["Product"]
                all_products[product] += 1
                text = source["Consumer complaint narrative"]
                nonempty += bool(text.strip())
                split = split_for(source["Date received"])
                if product not in CLASS_MAP or split is None or len(text.split()) < MIN_WHITESPACE_WORDS:
                    continue
                rows.append({
                    "complaint_id": source["Complaint ID"], "date_received": source["Date received"],
                    "product": product, "label": CLASS_MAP[product], "split": split,
                    "text": text, "word_count": len(text.split()), "text_sha256": digest_text(text),
                    "normalized_text_sha256": digest_text(normalise_exact(text)),
                    "template_text_sha256": template_key(text),
                })
    if len({row["complaint_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate complaint IDs in eligible source rows")
    initial_counts = Counter((r["split"], r["product"]) for r in rows)
    eligible_rows = len(rows)
    rows, exact_audit = remove_duplicate_groups(rows, "normalized_text_sha256")
    rows, template_audit = remove_duplicate_groups(rows, "template_text_sha256")
    retained_counts = Counter((r["split"], r["product"]) for r in rows)

    # Greedy deterministic selection with high lexical-overlap rejection. Inverted
    # postings find all candidate pairs sharing a shingle; the exact set Jaccard
    # comparison is performed only when its length-ratio upper bound can reach .85.
    selected, selected_shingles, inverted = [], [], defaultdict(set)
    near_rejections = []
    candidates_examined = Counter()
    compared_pairs = 0
    for split, (_, _, quota) in WINDOWS.items():
        for product in CLASS_MAP:
            candidates = sorted((r for r in rows if r["split"] == split and r["product"] == product), key=rank)
            accepted = 0
            for row in candidates:
                candidates_examined[(split, product)] += 1
                words = shingles(row["text"])
                if not words:
                    continue
                candidate_matches = set()
                for word in words:
                    candidate_matches.update(inverted.get(word, ()))
                duplicate_match = None
                for index in sorted(candidate_matches):
                    previous = selected_shingles[index]
                    if min(len(words), len(previous)) / max(len(words), len(previous)) < NEAR_DUPLICATE_JACCARD:
                        continue
                    compared_pairs += 1
                    intersection = len(words.intersection(previous))
                    similarity = intersection / (len(words) + len(previous) - intersection)
                    if similarity >= NEAR_DUPLICATE_JACCARD:
                        duplicate_match = (index, similarity)
                        break
                if duplicate_match is not None:
                    index, similarity = duplicate_match
                    near_rejections.append({"complaint_id": row["complaint_id"], "split": split,
                                            "matched_complaint_id": selected[index]["complaint_id"],
                                            "matched_split": selected[index]["split"], "jaccard": similarity})
                    continue
                index = len(selected)
                selected.append(row)
                selected_shingles.append(words)
                for word in words:
                    inverted[word].add(index)
                accepted += 1
                if accepted == quota:
                    break
            if accepted != quota:
                raise ValueError(f"Could not fill {split}/{product}: {accepted}/{quota}")

    # Direct audit of all selected cross-split pairs. Length pruning is exact for
    # detecting the stated threshold; no semantic-similarity claim is made.
    cross_split_pairs = 0
    surviving_near = []
    for right, right_set in enumerate(selected_shingles):
        for left in range(right):
            if selected[left]["split"] == selected[right]["split"]:
                continue
            cross_split_pairs += 1
            left_set = selected_shingles[left]
            if min(len(left_set), len(right_set)) / max(len(left_set), len(right_set)) < NEAR_DUPLICATE_JACCARD:
                continue
            inter = len(left_set.intersection(right_set))
            similarity = inter / (len(left_set) + len(right_set) - inter)
            if similarity >= NEAR_DUPLICATE_JACCARD:
                surviving_near.append([selected[left]["complaint_id"], selected[right]["complaint_id"], similarity])
    if surviving_near:
        raise AssertionError("Near-duplicate removal audit failed")

    local_path = cache_dir / "complaints.jsonl"
    local_path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in selected), encoding="utf-8")
    manifest_path = output_dir / "case_manifest.csv"
    fields = ["complaint_id", "date_received", "product", "label", "split", "word_count", "text_sha256", "normalized_text_sha256", "template_text_sha256"]
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in selected)
    count_table = []
    for split, (_, _, quota) in WINDOWS.items():
        for product in CLASS_MAP:
            count_table.append({"split": split, "product": product, "label": CLASS_MAP[product],
                                "initial_eligible": initial_counts[(split, product)],
                                "after_exact_and_template_dedup": retained_counts[(split, product)],
                                "candidates_examined_for_selection": candidates_examined[(split, product)], "selected": quota})
    (output_dir / "selection_counts.json").write_text(json.dumps(count_table, indent=2) + "\n", encoding="utf-8")
    provenance = {
        "schema_version": 1,
        "source": {"publisher": "Consumer Financial Protection Bureau", "archive_page": ARCHIVE_PAGE,
                   "url": SOURCE_URL, "archive_sha256": SOURCE_SHA256, "archive_bytes": SOURCE_BYTES,
                   "csv_member": CSV_NAME, "archive_rows": archive_rows, "nonempty_narrative_rows": nonempty,
                   "date_window": ["2024-04-01", "2024-07-31"],
                   "access_basis_url": "https://www.consumerfinance.gov/data-research/consumer-complaints/",
                   "access_basis": "The CFPB states that published complaint data is freely available to use, analyze and build on. The official FOIA archive supplies previously published narratives.",
                   "narrative_publication_context_url": "https://www.consumerfinance.gov/about-us/newsroom/the-cfpb-to-cease-discretionary-publication-of-complaint-narratives-and-visualizations/"},
        "labels": {"mapping": CLASS_MAP, "meaning": "The consumer-selected CFPB product category, used as a routing reference label; not independently verified ground truth, urgency, legal merit, or eligibility."},
        "selection": {"seed_string": SEED, "ordering": "Ascending SHA256(seed + '|' + complaint_id) within split and product; split order train, validation, test; product order is mapping insertion order.",
                      "windows_and_per_class_quotas": {k: {"start": v[0], "end": v[1], "per_class": v[2]} for k,v in WINDOWS.items()},
                      "minimum_whitespace_words": MIN_WHITESPACE_WORDS, "eligible_rows_before_dedup": eligible_rows,
                      "selected_rows": len(selected), "selected_counts": dict(Counter(r["split"] for r in selected)),
                      "scope": "Balanced five-category, temporally separated benchmark; excludes other products and does not reproduce natural complaint frequencies."},
        "deduplication": {"exact_normalization": "Unicode NFKC, casefold, collapse whitespace.",
                          "exact": exact_audit,
                          "template_normalization": "Exact normalization, replace whole-word runs of >=2 x characters with redactedtoken, digits with numbertoken, then retain lowercase ASCII letter tokens and join with spaces.",
                          "template": template_audit,
                          "group_policy": "Exclude entire groups with conflicting product labels; otherwise retain the earliest date_received then smallest numeric complaint_id before sampling.",
                          "near_duplicate_method": "Exact Jaccard overlap of sets of 5-word shingles from template-normalized text; greedy rejection against all previously selected cases, followed by a direct audit of every selected cross-split pair.",
                          "near_duplicate_threshold": NEAR_DUPLICATE_JACCARD,
                          "near_duplicate_candidates_rejected": len(near_rejections),
                          "cross_split_near_duplicate_candidates_rejected": sum(r["split"] != r["matched_split"] for r in near_rejections),
                          "selection_pair_comparisons": compared_pairs,
                          "selected_cross_split_pairs_audited": cross_split_pairs,
                          "selected_cross_split_pairs_at_or_above_threshold": len(surviving_near),
                          "limits": "These exact and lexical template checks do not rule out paraphrases, shared short boilerplate, related complaints, or model-pretraining contamination."},
        "publication": {"public_manifest_fields": fields, "public_narratives_included": False,
                        "local_narrative_path": ".cache/complaints.jsonl", "local_narrative_file_sha256": digest_file(local_path),
                        "manifest_sha256": digest_file(manifest_path),
                        "note": "Only public complaint IDs, dates, category labels, length counts and content fingerprints are published. Narrative text is used locally as model input but is not redistributed in project artifacts. Company and geographic metadata columns are not separately used as model features; the narrative itself may contain company references or other residual details."},
    }
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (cache_dir / "near_duplicate_rejections.json").write_text(json.dumps(near_rejections, indent=2) + "\n", encoding="utf-8")
    return provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    result = prepare(args.cache_dir, args.output_dir)
    print(json.dumps({"selected": result["selection"], "deduplication": result["deduplication"], "manifest_sha256": result["publication"]["manifest_sha256"]}, indent=2))
