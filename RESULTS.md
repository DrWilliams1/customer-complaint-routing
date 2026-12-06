# Measured results

The prespecified validation rule selected **TF-IDF + logistic regression**. That choice and each method's review threshold were frozen before test evaluation. The later test split contains **375 real complaints**; all three methods were evaluated on the same cases and complaint prefixes.

## Classification and processing time

| Method | Test accuracy | Test macro F1 | Invalid outputs | Median processing ms/case |
| --- | --- | --- | --- | --- |
| TF-IDF + logistic regression | 85.1% | 0.852 | 0 | 0.19 |
| MiniLM + logistic regression | 86.7% | 0.867 | 0 | 60.16 |
| Prompted FLAN-T5-small | 24.8% | 0.157 | 1 | 230.09 |

Macro F1 gives equal weight to the five task categories. Invalid generative responses count as errors and false negatives for their reference category; they are not silently mapped to a valid class. The reported labels are consumer-selected product categories, not independently verified conclusions about the complaints.

| FLAN output status | Test cases |
| --- | --- |
| invalid_format | 1 |
| valid | 374 |

The parser trims surrounding whitespace and accepts one uppercase A–E code. It also verifies that the first emitted token is the canonical tokenizer token for that code, so its recorded first-step likelihood refers to the emitted code. Invalid generated text is not included in the public evidence.

![Classification and review trade-offs](results/routing_overview.png)

Timing dots show the three measured test passes; the processing-time axis is logarithmic. Coverage/error curves are descriptive test views across the fixed grid. Diamonds mark the validation-selected policies when they accept any test cases; a method with an all-review policy has no such point. The dashed line is the 10% validation target, not a guaranteed test error limit.

## Automatic routing versus human review

| Method | Frozen threshold | Auto-routed | Review | Coverage | Auto-route errors | Error rate | 95% Wilson interval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF + logistic regression | 0.26 | 363 | 12 | 96.8% | 46/363 | 12.7% | 9.6%–16.5% |
| MiniLM + logistic regression | 0.34 | 363 | 12 | 96.8% | 42/363 | 11.6% | 8.7%–15.3% |
| Prompted FLAN-T5-small | all review | 0 | 375 | 0.0% | 0/0 | undefined | undefined |

- **TF-IDF + logistic regression:** automatically routed 363 of 375 cases (96.8%); 46 routes disagreed with the recorded category. Its test automatic-route error rate was above the 10% validation target.
- **MiniLM + logistic regression:** automatically routed 363 of 375 cases (96.8%); 42 routes disagreed with the recorded category. Its test automatic-route error rate was above the 10% validation target.
- **Prompted FLAN-T5-small:** no validation threshold met the error/support rule, so all 375 test cases were assigned to human review. Its automatic-route error rate is undefined.

The 10% threshold-search target was applied to validation observations, not enforced using test labels. The test error interval is descriptive uncertainty for the accepted subset; it does not account for all template dependence, quota sampling, distribution changes, or adaptive threshold selection. These balanced-sample coverage figures are not production staffing forecasts. A case sent to review is an abstention, not a demonstrated human-corrected answer; no human-review accuracy or review time was measured.

## What validation selected

| Method | Validation macro F1 | Chosen threshold | Accepted validation cases | Accepted errors | Observed error |
| --- | --- | --- | --- | --- | --- |
| TF-IDF + logistic regression | 0.892 | 0.26 | 363 | 34 | 9.4% |
| MiniLM + logistic regression | 0.891 | 0.34 | 367 | 36 | 9.8% |
| Prompted FLAN-T5-small | 0.119 | all review | 0 | 0 | undefined |

The threshold grid was 0.00–1.00 in 0.01 steps. A candidate needed at least 50 accepted validation cases and observed error no higher than 10%; selection maximized accepted count, breaking ties toward the lowest threshold. Invalid outputs were never accepted. The method choice used validation macro F1, with validation processing time and method name as tie-breakers. The test set was not used to tune models, prompts, category descriptions, or thresholds. Ranking differences on this one validation sample are not a statistical significance test.

Logistic-regression scores are maximum predicted class probabilities. FLAN's score is the emitted code token's first-step probability over the full vocabulary. Neither was calibrated for this task. A threshold value therefore has a method-specific meaning and should not be compared numerically across methods.

## Performance by category

| Reference category | Test cases | TF-IDF recall | MiniLM recall | FLAN recall |
| --- | --- | --- | --- | --- |
| Checking / savings | 75 | 82.7% | 80.0% | 100.0% |
| Credit card | 75 | 74.7% | 77.3% | 2.7% |
| Mortgage | 75 | 93.3% | 92.0% | 9.3% |
| Debt collection | 75 | 89.3% | 92.0% | 0.0% |
| Student loan | 75 | 85.3% | 92.0% | 12.0% |

Recall measures recovery of each recorded category when every prediction is scored. The separate table below shows accepted routes by the true reference category; the error count includes accepted routes that went to a different category.

| Reference category | TF-IDF automatic routes | MiniLM automatic routes | FLAN automatic routes |
| --- | --- | --- | --- |
| Checking / savings | 72/75; 11 errors | 70/75; 11 errors | 0/75; 0 errors |
| Credit card | 72/75; 16 errors | 73/75; 16 errors | 0/75; 0 errors |
| Mortgage | 73/75; 3 errors | 73/75; 5 errors | 0/75; 0 errors |
| Debt collection | 74/75; 7 errors | 72/75; 4 errors | 0/75; 0 errors |
| Student loan | 72/75; 9 errors | 75/75; 6 errors | 0/75; 0 errors |

A single global threshold can distribute review work unevenly across categories. The project does not evaluate demographic disparities or infer protected characteristics from narrative text.

The confusion matrix below shows the method selected on validation; rows are recorded product labels and columns are predictions.

![Selected method confusion matrix](results/selected_confusion.png)

## Timing evidence

| Method | Minimum test pass (s) | Median test pass (s) | Maximum test pass (s) | Feature fitting / training (s) |
| --- | --- | --- | --- | --- |
| TF-IDF + logistic regression | 0.069 | 0.072 | 0.095 | 0.617 |
| MiniLM + logistic regression | 20.023 | 22.559 | 30.054 | 89.797 |
| Prompted FLAN-T5-small | 72.134 | 86.283 | 89.788 | not trained here |

Each test pass processes the same 375 complaints. The three repetitions are timing repeats, not additional independent test examples. The timer includes text vectorization or tokenization, model inference, and output parsing after models have loaded. It excludes archive downloads, model loading, common-prefix construction, file writes, and application/network overhead.

The supervised preparation time includes TF-IDF fitting and logistic regression, or training-text embedding and logistic regression, respectively. FLAN has no task-specific fitting stage here; its pretrained model, startup cost, and earlier training were not free or measured as zero-cost deployment. No peak-memory or monetary-cost comparison was performed.

The run used **INTEL(R) XEON(R) PLATINUM 8573C**, Python 3.12.16, PyTorch 2.6.0+cpu, and Transformers 4.57.6, with two compute threads, CPU float32 neural models, eager attention, embedding batch size 16, and generation batch size 8. The shared host can introduce timing variability. Full settings are in [run_metadata.json](results/reference_run/run_metadata.json) and [protocol.json](results/reference_run/protocol.json).

## Real-data and input checks

The final experiment retained 2,000 of 2,000 prepared cases; 0 were excluded by the additional effective-prefix duplicate rule. The final split contains 1,250 training, 375 validation, and 375 test cases.

| Split | Cases | Shortened narratives | Median retained words | Max MiniLM tokens | Max FLAN prompt tokens |
| --- | --- | --- | --- | --- | --- |
| train | 1250 | 529 | 160 | 256 | 512 |
| validation | 375 | 140 | 148 | 256 | 512 |
| test | 375 | 146 | 156 | 256 | 512 |

Every method received the same bounded complaint text. The prompt includes category instructions in addition to that shared text. The data preparation audit removed exact/template duplicates and rejected high-overlap word-shingle cases before model execution; the common-input stage separately checks the prefixes actually supplied to the models. These audits reduce identifiable leakage but do not establish independence of all related complaints or exclude every possible pretraining overlap.

Across repeat checks, there were **0 changed predicted labels** and a maximum absolute routing-score difference of **0**. Repeated predictions are not additional evidence of accuracy. Source model files, code, public manifests, and input hashes are recorded for reproduction.

## Practical interpretation

The observed 10% automatic-route error target did not transfer from validation to the later test sample. Both supervised methods routed 96.8% of test cases automatically, but TF-IDF made 46 errors among 363 accepted routes (12.7%) and MiniLM made 42 (11.6%). The published thresholds remain the validation-selected values; the test curves were not used to repair that outcome.

TF-IDF was the fastest method measured and narrowly led validation macro F1. MiniLM had the higher test macro F1 (0.867 versus 0.852), while taking more CPU processing time. This reversal is reported openly; it does not replace the prespecified TF-IDF selection or establish statistical superiority for either method.

Each method uses one fixed configuration; this is not a comparison of fully tuned optima. The generative result evaluates one small checkpoint, one fixed zero-shot prompt, and one strict category-code protocol. It does not establish the performance of larger models, alternative prompts, examples in the prompt, or task-specific fine-tuning.

Before deployment, evaluate the intended category mix, longer/full narratives, out-of-scope products, changed wording, service overhead, and actual review performance. The sample covers only five product categories in a historical four-month window and deliberately balances those categories. A successful benchmark route is agreement with a recorded product label; it is not proof that a complaint was correctly resolved or that its allegation was true.

## Saved evidence

| File | Contents |
| --- | --- |
| [summary.csv](results/reference_run/summary.csv) | Validation/test classification and routing summaries |
| [selection.json](results/reference_run/selection.json) | Validation-only method choice and frozen review policies |
| [test_predictions.jsonl](results/reference_run/test_predictions.jsonl) | Every test prediction, routing score, decision, and correctness flag |
| [validation_predictions.jsonl](results/reference_run/validation_predictions.jsonl) | Every validation prediction used by selection |
| [timings.csv](results/reference_run/timings.csv) | All measured validation/test pass timings |
| [per_class.csv](results/reference_run/per_class.csv) | Test precision, recall, F1, and support by category |
| [routing_curves.csv](results/reference_run/routing_curves.csv) | Descriptive test coverage/error values across the fixed grid |
| [input_manifest.csv](results/reference_run/input_manifest.csv) | Case identities, split, clipping lengths, and shared-input hashes |
| [repeat_checks.json](results/reference_run/repeat_checks.json) | Prediction/score comparisons across timing repetitions |
| [training.json](results/reference_run/training.json) | Task-specific training/feature preparation measurements |

Test routing curves are diagnostic views of the fixed methods. They are not used to choose a replacement threshold after seeing the test set. Complaint narratives and invalid generated text are excluded from these public files; the [data preparation instructions](data/README.md) reconstruct the inputs locally.
