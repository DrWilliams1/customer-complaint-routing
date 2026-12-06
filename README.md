# Customer Complaint Routing

## Accuracy, processing time, and human review on real CFPB complaints

**Joe B. Williams**

Which text-classification method can route complaints to a product team accurately and quickly, and how much work should remain with a person?

This project compares a word-based classifier, an embedding-based classifier, and a prompted local language model on **real consumer complaints** from the CFPB's official public archive. It uses chronological training, validation, and test windows, checks duplicates, selects routing thresholds on validation data, and evaluates the frozen choices on later complaints.

**[Open the executed notebook](Customer_Complaint_Routing.ipynb)** · [Measured results](RESULTS.md) · [Data provenance](data/provenance.json)

The notebook opens in review mode. Its saved tables, figures, and measurements can be read without downloading a model, paying for an API, or using a GPU.

## Measured results

The validation rule selected **TF-IDF + logistic regression** before the held-out test was evaluated. The final workload contains **1,250 training, 375 validation, and 375 test complaints**.

| Method | Test accuracy | Test macro F1 | Invalid outputs | Median processing ms/case |
| --- | --- | --- | --- | --- |
| TF-IDF + logistic regression | 85.1% | 0.852 | 0 | 0.19 |
| MiniLM + logistic regression | 86.7% | 0.867 | 0 | 60.16 |
| Prompted FLAN-T5-small | 24.8% | 0.157 | 1 | 230.09 |

Processing time is batched elapsed time divided by complaint count on the recorded CPU; it is not individual request latency.

**The main operational finding: the validation error target did not transfer to the later test sample.** Both supervised policies automatically routed 363 of 375 complaints (96.8%), but their observed routing errors were 12.7% for TF-IDF and 11.6% for MiniLM, above the 10% target. FLAN qualified for no automatic-routing threshold and sent every case to review. MiniLM had the higher test macro F1; TF-IDF remains the method selected by the prespecified validation rule.

![Classification performance and the review trade-off](results/routing_overview.png)

The processing-time axis is logarithmic. Diamonds mark validation-selected routing policies; the test curves are diagnostic views, not a reason to retune the policy after evaluation.

## The business decision

The task is to assign a complaint to one of five product categories: checking/savings, credit card, mortgage, debt collection, or student loan. An uncertain prediction can instead go to human review.

The reference label is the product selected in the CFPB complaint record. It is a routing target, not independently verified ground truth about the complaint's substance. The project does not decide eligibility, financial outcomes, legal liability, or whether a consumer's allegation is true.

The experiment asks two separate questions:

1. How well does each method classify every test complaint?
2. After choosing a threshold using validation data, how many test complaints are routed automatically, and how often are those routes wrong?

## Three methods

| Method | Representation and decision | Labeled training data |
| --- | --- | --- |
| TF-IDF + logistic regression | Word unigrams/bigrams, up to 20,000 features; fixed `C=1` | Uses the training split |
| MiniLM embeddings + logistic regression | Frozen, normalized `all-MiniLM-L6-v2` sentence embeddings; fixed `C=1` | Uses the same training split |
| Prompted FLAN-T5-small | Fixed prompt asks for one of five category codes; greedy decoding and strict parsing | No task-specific training examples |

This is a comparison of practical methods with different training requirements, not an equal-parameter or equal-training-data contest. No pretrained neural model is fine-tuned in this experiment. The two supervised methods use the same labeled training cases; the prompted model uses the category descriptions alone.

Each method uses one fixed configuration. The results do not compare every method's best achievable performance after tuning.

All methods receive the **same complaint prefix**. Preparation starts with the first 200 whitespace-delimited words and retains the longest prefix that fits both the MiniLM input budget and the complete FLAN prompt budget. That prevents one method from silently receiving more complaint text. Retained lengths and input hashes are recorded, and duplicate model-input prefixes receive a separate check before fitting.

FLAN must return exactly one valid category code after the documented normalization. An invalid answer remains an invalid prediction and goes to review; it is never silently assigned to another category. Both classifiers read class labels from their fitted class mapping rather than assuming a score position represents a particular label.

## Real data and chronological splits

The source is the CFPB's **April–July 2024 complaint-narratives archive**, downloaded from its official FOIA reading room. The ZIP is approximately 77 MB. Its exact URL and SHA-256 fingerprint are recorded so the workload can be reconstructed.

| Split | Complaint dates | Prepared sample |
| --- | --- | ---: |
| Training | April–May 2024 | 250 per category |
| Validation | June 2024 | 75 per category |
| Test | July 2024 | 75 per category |

The preparation script keeps nonempty narratives with at least 20 whitespace words, removes normalized exact and template duplicates, excludes duplicate groups with conflicting product labels, and selects cases in a deterministic hash order. It also rejects selected cases with high word-shingle similarity and audits selected cross-split pairs. These checks reduce recognizable duplicate leakage; they cannot prove that every semantic duplicate has been removed. [Data notes](data/README.md) and the provenance files contain the exact rules, counts, and remaining limitations.

The deliberate category balance supports a controlled comparison. It does **not** reproduce natural complaint prevalence, so observed review coverage is not a forecast of a real organization's staffing needs. The final measured split counts are reported in the results and notebook.

The repository includes case IDs, dates, categories, hashes, and predictions. Full narratives remain in an ignored local cache when the source data is rebuilt. No complaint text or invalid generated text is redistributed in the published evidence.

## Select a review threshold without using test labels

Each method has its own routing score. Logistic regression uses its highest predicted class probability. FLAN uses the emitted category token's first-step probability over the full vocabulary. These scores are **uncalibrated** and are not numerically comparable between methods.

For each method, the validation-only rule searches thresholds from 0.00 to 1.00 in steps of 0.01. It chooses the greatest automatic-routing coverage with an observed error rate no higher than 10% and at least 50 accepted validation cases. Ties choose the lowest threshold. If no threshold qualifies, every case goes to review. Invalid predictions always go to review.

The selected thresholds are frozen before test evaluation. The test results show automatic-route coverage, accepted errors, review count, per-class coverage, and a Wilson interval for the observed automatic-route error rate. Passing the validation rule does not guarantee a 10% error ceiling on new data. A zero accepted count has an undefined error rate, not a zero error rate.

Review counts mean cases **flagged for a person**, not cases that were actually reviewed. The experiment does not assume that human review fixes every error and does not measure human-review time or accuracy.

The prespecified method-selection rule uses validation macro F1, with validation processing time as the tie-breaker. All three methods' test results are reported, including poor or invalid outputs; the preferred method is not changed after seeing test results.

The 10% target is an illustrative experiment setting, not a recommended tolerance for every business. Results for the prompted method apply to this one small model and fixed zero-shot prompt, not to generative classification in general.

## Timing and reproducibility

The reference experiment uses CPU execution, float32 neural models, and two compute threads. Model revisions, file hashes, dependency versions, source hashes, inputs, predictions, and environment details are retained. Training/preparation time is reported separately from prediction time.

Prediction timing covers the implemented text-to-prediction workflow after model loading. Batched elapsed time divided by case count is **amortized processing time**, not the latency of an individual live request. Repeated test measurements show timing variability on the same cases; they are not additional independent test examples. The host is shared, and results do not establish production throughput, a GPU comparison, or monetary savings.

## Run locally

Use Python 3.12 and the **complete repository**. The notebook depends on its companion modules, public manifests, and saved results; opening a copied notebook alone is insufficient.

Windows PowerShell:

```powershell
git clone https://github.com/DrWilliams1/customer-complaint-routing.git
cd customer-complaint-routing
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install jupyterlab
.venv\Scripts\python -m jupyter lab Customer_Complaint_Routing.ipynb
```

On Linux, create the environment with `python3.12 -m venv .venv` and replace `.venv\Scripts\python` with `.venv/bin/python`.

The notebook defaults to `RUN_EXPERIMENT = False`, which reads the committed evidence. To rebuild the real-data sample locally:

```powershell
.venv\Scripts\python prepare_data.py
```

That command downloads the official archive if needed, checks its fingerprint, and creates the local narrative cache. Model weights are downloaded separately on the first fresh experiment. Initial downloads require internet access; no API key, paid inference service, or GPU is required.

Run the complete comparison in a fresh output folder:

```powershell
.venv\Scripts\python experiment.py
```

The default writes a timestamped directory under `runs/`. To choose one, use `python experiment.py --output runs/my_run`; the destination must not already exist. An alternative local sample can be supplied with `--data`, but its IDs, labels, dates, and text hashes must match the public manifest. The committed reference evidence is preserved.

Recreate figures and summary tables for a fresh run with:

```powershell
.venv\Scripts\python report.py --results runs/my_run --figure-dir runs/my_run
```

Setting `RUN_EXPERIMENT = True` in the notebook performs the same fresh experiment and rebuilds the local sample first if it is missing. Leave the flag false to inspect saved results. The embedding implementation uses the official model's attention-masked mean pooling and normalization directly through Transformers; a separate Sentence Transformers package is not required.

Run the focused routing-metric checks with:

```powershell
.venv\Scripts\python -m unittest discover -s tests
```

## Use Google Colab

Choose a CPU runtime. Open the notebook from this repository using **File → Open notebook → GitHub**. Before the project cells, run this setup cell:

```python
from pathlib import Path
import os
import subprocess
import sys

project = Path('/content/customer-complaint-routing')
if not project.exists():
    subprocess.check_call([
        'git', 'clone',
        'https://github.com/DrWilliams1/customer-complaint-routing.git',
        str(project),
    ])
os.chdir(project)
subprocess.check_call([
    sys.executable, '-m', 'pip', 'install',
    'torch==2.6.0', '--index-url', 'https://download.pytorch.org/whl/cpu',
])
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])
```

If Colab requests a restart after installation, restart the runtime and rerun the directory setup before continuing. For a fresh experiment, rebuild the data with `prepare_data.py`, then enable `RUN_EXPERIMENT`. A Windows folder is not automatically available inside Colab. The reference run was measured in its recorded environment; a Colab rerun produces a separate measurement on different hardware.

## Repository guide

| File or directory | Purpose |
| --- | --- |
| `Customer_Complaint_Routing.ipynb` | Executed project walkthrough and business interpretation |
| `experiment.py` | Common inputs, classifier fitting, prediction, selection, and timing |
| `generation.py` | Fixed FLAN prompt, strict output parser, and routing score |
| `metrics.py` | Classification and selective-routing calculations |
| `report.py` | Recreate tables, routing coverage, and confusion-matrix figures |
| `prepare_data.py` | Download and reconstruct the real-data sample |
| `data/` | Public case manifest, provenance, and selection counts |
| `results/` | Saved reference predictions, measurements, and figures |
| `embedding_model_manifest.json` | Pinned MiniLM checkpoint and expected file hashes |
| `generation_model_manifest.json` | Pinned FLAN checkpoint and expected file hashes |
| `RESULTS.md` | Findings, uncertainty, and limits |

## Sources and scope

The conceptual starting point is Chapter 4, “Text Classification,” in *Hands-On Large Language Models* by Jay Alammar and Maarten Grootendorst. This project supplies its own complaint-routing task, real-data selection, temporal evaluation, model comparison, and human-review policy.

- [Official CFPB narrative archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/)
- [CFPB complaint database and data-use context](https://www.consumerfinance.gov/data-research/consumer-complaints/)
- [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [FLAN-T5-small model card](https://huggingface.co/google/flan-t5-small)

The CFPB describes its published complaint data as freely available to use, analyze, and build on, and notes that complaints are not a statistical sample of all consumers' experiences. Model licenses remain Apache-2.0. Original project code is MIT licensed; the project license does not replace source-data or model terms. This study evaluates routing to recorded product categories, not financial advice or the correctness of the complaints' allegations.
