# Real complaint data and provenance

The project uses **2,000 real public CFPB complaint narratives** from April–July 2024. The full text is downloaded locally from the [official CFPB narratives archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/), rather than redistributed in this repository.

The source ZIP contains 839,903 records and 276,332 nonempty narratives. The experiment restricts the task to five consumer-selected product categories: checking or savings accounts, credit cards, mortgages, debt collection, and student loans. These source categories are routing reference labels, not independently verified judgments about the complaint or a consumer's circumstances.

## Public files and local text

| Location | Contents |
| --- | --- |
| `case_manifest.csv` | Complaint ID, date, category, split, length and text fingerprints for each selected case |
| `provenance.json` | Official source URL, ZIP checksum, selection rules, duplicate checks and publication scope |
| `selection_counts.json` | Eligible and selected counts by category and split |
| `../.cache/complaints.jsonl` | Locally reconstructed narrative text and the corresponding metadata; ignored by Git |

Narratives, company fields, geography, and any residual personal details in the public source are not included in published project artifacts. Only narrative text is used as model input; the product category is the target. The model-input clipping rules and derived input hashes are documented separately by the experiment.

## Chronological sampling

| Split | Receipt dates | Per category | Total |
| --- | --- | ---: | ---: |
| Train | April 1–May 31, 2024 | 250 | 1,250 |
| Validation | June 1–30, 2024 | 75 | 375 |
| Test | July 1–31, 2024 | 75 | 375 |

Eligible narratives must contain at least 20 whitespace-separated words. After duplicate removal, cases are ranked by `SHA256("20261206" + "|" + complaint_id)` within each category and time window. No model outputs or measured classification results are used to select cases. The deliberately balanced sample does not reproduce natural complaint frequencies, so its review workload is a benchmark result rather than a production volume estimate. Products outside these five categories are not evaluated.

## Duplicate checks

1. Normalize the eligible archive's narrative text with Unicode NFKC, case folding and collapsed whitespace. Exclude every group with conflicting product labels; otherwise retain the earliest receipt date and then the smallest numeric complaint ID.
2. Repeat the group check with template normalization: normalize runs of redacted `X` characters and digits, retain lowercase ASCII word tokens, and ignore punctuation.
3. During deterministic sampling, reject a candidate if its set of five-word template-normalized shingles has Jaccard overlap of at least **0.85** with an already selected case. Replacements follow the same fixed ranking.
4. Directly check every selected cross-split pair for that threshold.

The exact pass removes 8,660 same-product duplicate rows and 2,160 rows in 23 conflicting-product groups. The template pass removes another 98 same-product duplicate rows and two conflicting-product rows. Sampling rejects 13 high-overlap candidates, including one matching a previously selected case in a different split. The audit checks **1,078,125 cross-split pairs** and finds none at or above the stated threshold.

These checks address exact copies and strong lexical templates. They do not establish semantic independence, exclude all related complaints, or rule out short shared opening text or model-pretraining contamination. The experiment separately audits the actual shortened model inputs.

## Reconstruct the data

From the complete repository, with its dependencies installed:

```bash
python prepare_data.py
```

The script downloads the 77,142,558-byte official archive once into `.cache/`, verifies its pinned SHA-256, streams its CSV, reconstructs the sample, and writes the public manifest and local text. It refuses an archive whose checksum differs. To preserve committed metadata while rebuilding:

```bash
python prepare_data.py --cache-dir .cache/rebuild --output-dir runs/rebuilt_data
```

The second command downloads the same archive into the chosen cache directory unless it is already there. It does not load a model. Network access is required for the first download; no account or paid API is required.

## Source and interpretation

- Source export: [April 2024 through July 2024 ZIP](https://files.consumerfinance.gov/f/documents/CCDB_Export_6_April_2024_through_July_2024.zip).
- ZIP SHA-256: `c8a6fb0d98287958e2c19b47e1a4211c4e43225d27123a3ca08d730a2b4ae0a5`.
- The CFPB states that its published complaint data is [freely available to use, analyze, and build on](https://www.consumerfinance.gov/data-research/consumer-complaints/). The selected narratives were previously published and are supplied through the official FOIA archive. This does not make them verified allegations or a representative survey of consumers.
- The project's MIT license applies to its code. The public-source data retains its source terms; the project does not assert ownership of complaint narratives.
