# Predictive maintenance: gradient boosting, a cost-based decision threshold, and a maintenance brief

![Precision-recall curves for the final model and the three baselines](docs/figures/pr_curves.png)

[![CI](https://github.com/maharshibandari/hybrid-ml-llm-predictive-maintenance/actions/workflows/ci.yml/badge.svg)](https://github.com/maharshibandari/hybrid-ml-llm-predictive-maintenance/actions/workflows/ci.yml) ![MIT licence](https://img.shields.io/badge/license-MIT-blue) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

| | |
| --- | --- |
| **What it is** | Predictive maintenance on the UCI AI4I 2020 sensor dataset: download and SHA-256 check, physics-aware features, gradient boosting, a decision threshold fitted to the cost of a missed failure, per-failure-mode models, and a maintenance brief behind a CLI and a FastAPI service. |
| **Headline result** | 5-fold cross-validation PR-AUC **0.891** against a 0.423 logistic baseline; time-ordered holdout PR-AUC **0.801**. |
| **Stack** | Python 3.10+, scikit-learn, pandas, FastAPI. CPU only, no GPU, no API key. |
| **Tests** | 76 pytest tests; GitHub Actions CI runs them, then a reduced end-to-end pipeline. |
| **Where to start** | [Quickstart](#quickstart) - three commands from a clean clone. |


A working predictive-maintenance pipeline on the [UCI AI4I 2020 dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset): download and checksum, physics-aware feature engineering, a gradient-boosting failure model, a decision threshold fitted to what a miss actually costs, per-failure-mode heads, a sensitivity sweep, and a maintenance brief that a template renders by default and an OpenAI-compatible model can render instead.

The point of the repo is the part most failure-prediction demos skip: the model outputs a probability, and turning that into "inspect this machine" is a cost decision that has to be fitted and reported, not assumed at 0.5.

```
download + SHA-256  ->  features (power, wear x torque, temperature gap)  ->  GBM failure model
        ->  cost-based threshold, fitted out-of-fold  ->  per-mode heads  ->  sensitivity sweep
        ->  maintenance brief (template, or LLM behind the same interface)
```

## Results

Everything below was measured by `pdmaint all` on this machine and is reproduced verbatim in [`reports/results.md`](reports/results.md). The dataset is 10,000 rows with 339 failures (3.39%) and 24 rows carrying more than one failure mode.

### 5-fold stratified cross-validation, threshold fitted inside each fold

| model | PR-AUC | ROC-AUC | recall | precision | alarms / 1000 | cost / 1000 | threshold |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **final: GBM + physics features** | **0.891 ± 0.024** | **0.979** | **0.867** | **0.693** | **42.7** | **58.3** | **0.056** |
| baseline: GBM, raw sensors | 0.807 ± 0.045 | 0.974 | 0.852 | 0.502 | 57.8 | 78.9 | 0.061 |
| baseline: logistic regression, raw sensors | 0.423 ± 0.070 | 0.898 | 0.599 | 0.268 | 76.2 | 191.9 | 0.766 |
| baseline: isolation forest, raw sensors | 0.103 ± 0.031 | 0.731 | 0.133 | 0.158 | 29.2 | 318.7 | 0.971 |

Cost is in false-alarm units: one missed failure counts 10, one false alarm counts 1. `cost / 1000` is the expected cost per 1,000 machines scored. The threshold column is the mean of the five per-fold thresholds; the deployment model shipped in `artifacts/final_model.pkl` uses 0.086, fitted on the pooled out-of-fold predictions (47 misses, 101 false alarms, cost 57.1 per 1,000).

### Time-ordered holdout: train on the first 70% of the run, test on the last 30%

Trained on 7,000 rows (278 failures), tested on 3,000 rows (61 failures), threshold 0.068 fitted on the training portion only.

| metric | value |
| --- | --- |
| PR-AUC | 0.801 |
| ROC-AUC | 0.959 |
| recall | 0.754 |
| precision | 0.767 |
| alarms per 1,000 | 20.0 |
| cost per 1,000 | 54.7 |
| Brier | 0.0062 |

### Per-failure-mode recall (out-of-fold, at the fitted threshold)

| mode | meaning | positives | caught | recall |
| --- | --- | --- | --- | --- |
| TWF | tool wear failure | 46 | 10 | 0.217 |
| HDF | heat dissipation failure | 115 | 115 | 1.000 |
| PWF | power failure | 95 | 94 | 0.989 |
| OSF | overstrain failure | 98 | 97 | 0.990 |
| RNF | random failure | 19 | 1 | 0.053 |
| - | failure with no mode set | 9 | 0 | 0.000 |

### Per-mode heads (one classifier per mode)

| mode | positives | PR-AUC | ROC-AUC | recall at head threshold | alarms / 1,000 |
| --- | --- | --- | --- | --- | --- |
| TWF | 46 | 0.098 | 0.960 | 0.022 | 0.1 |
| HDF | 115 | 1.000 | 1.000 | 1.000 | 11.5 |
| PWF | 95 | 0.929 | 0.999 | 1.000 | 11.8 |
| OSF | 98 | 0.997 | 1.000 | 0.969 | 10.4 |
| RNF | 19 | 0.004 | 0.633 | 0.000 | 0.0 |

### The operating point is a business decision

| cost ratio (miss : false alarm) | threshold | recall | precision | alarms / 1,000 | cost / 1,000 |
| --- | --- | --- | --- | --- | --- |
| 1:1 | 0.613 | 0.764 | 0.938 | 27.6 | 9.7 |
| 2:1 | 0.388 | 0.791 | 0.907 | 29.6 | 17.0 |
| 5:1 | 0.138 | 0.841 | 0.776 | 37.3 | 35.8 |
| **10:1 (default)** | **0.056** | **0.867** | **0.693** | **42.7** | **58.3** |
| 20:1 | 0.008 | 0.903 | 0.423 | 72.5 | 107.9 |
| 50:1 | 0.002 | 0.953 | 0.259 | 134.6 | 182.3 |

A hand-picked 0.5 would have cost 76.9 per 1,000 at 77.9% recall; the fitted threshold costs 58.3 at 86.7%. The full fixed-threshold table is in `reports/results.md`.

### Figures

![Precision-recall, out-of-fold](docs/figures/pr_curves.png)

*Out-of-fold precision-recall for all four models. The AP in the legend is computed on pooled out-of-fold predictions, so it differs in the third decimal from the mean-of-folds PR-AUC in the table.*

![Operating point against the cost assumption](docs/figures/cost_sensitivity.png)

![Per-mode recall](docs/figures/mode_recall.png)

## What the numbers do and do not show

**The headline number is inflated by how this dataset was made, and you should discount it.** AI4I 2020 is synthetic. Its failure labels are generated by threshold rules over the same sensor columns a model is given: power failure is power outside roughly 3.5-9 kW, heat dissipation failure is a temperature gap under 8.6 K with speed under 1,380 rpm, overstrain failure is wear times torque above a type-dependent limit. The two strongest features by permutation importance are `wear_torque` (+269 cost when shuffled) and `power_w` (+153) - the two quantities OSF and PWF are *defined* in. So a PR-AUC of 0.891 largely measures that the model recovered the labelling function. That is a real end-to-end check that download, features, fitting, thresholding and reporting all work. It is not evidence that this model predicts failures on a real machine.

**The per-mode table is where that shows up.** HDF, PWF and OSF recall are at or near 1.0 because those modes are deterministic functions of the inputs. TWF sits at 0.217 and RNF at 0.053, and no sensor model will fix that: in the generator, TWF is drawn at random among tools past 200 minutes of wear, and RNF is a 0.1% random flip unrelated to any reading. A per-mode head for TWF reaches PR-AUC 0.098 and RNF 0.004 - the heads are reporting the same fact from a different angle. If someone quotes one aggregate recall for this dataset, this is the structure hiding inside it.

**The physics features earn their place, but less than they look like they should.** The raw-sensor GBM reaches 0.807 PR-AUC, so engineering adds about 0.08. A tree can rebuild power and wear-times-torque from the raw sensors almost exactly, because they are monotone transforms of columns it already has. The gain that matters is precision at comparable recall: 0.693 against 0.502, and cost 58.3 against 78.9 per 1,000.

**The unsupervised baseline fails, and that is the answer, not a bug.** An isolation forest on the same sensors gets PR-AUC 0.103 and catches 13% of failures. Failures here are not global outliers; they are threshold crossings in specific corners of the operating envelope, and a density model has no reason to rank them high. If someone proposes skipping labels for this problem, this is the number to argue with.

**Logistic regression at 0.423 says the boundary is not linear** in the raw sensors. That baseline is there to make the boosters' advantage legible, not to be tuned.

**The cross-validation number is optimistic relative to the holdout, and the gap is the interesting part.** 0.891 PR-AUC and 0.867 recall in CV against 0.801 and 0.754 on the last 30% of the run. The failure rate is not stationary across the file - the middle third carries roughly 2.4x the rate of the first and last thirds - so the time-ordered split is genuinely harder. Read CV as an upper bound and the holdout as the more realistic estimate for a later slice of production.

**The threshold is low (0.056 mean per fold, 0.086 pooled) because misses are expensive, and that is deliberate.** At 10:1 the pipeline accepts 42.7 alarms per 1,000 machines (4.3%) to catch 86.7% of failures. At 1:1 the same model sits at 0.613 and 93.8% precision. Neither is "correct"; the table above exists so the choice is explicit.

**The probabilities are not calibrated.** Brier 0.0062 looks excellent mostly because failures are rare, and the model saturates near 1.0 on extreme rows - the brief says so when it happens. Use the ranking and the threshold, not the third decimal of a probability.

**Costs are in false-alarm units, not currency.** I do not have a rupee or dollar figure for an unplanned stop on this line, so the 10:1 ratio is a stated assumption rather than a measurement. Change `--cost-ratio` and the whole operating point moves with it.

## How it works

**Data.** The CSV is downloaded from UCI at run time and verified against a pinned SHA-256 (`dc6630cd…8a8e`), so results are traceable to a byte-identical input and a republished archive fails loudly instead of silently changing the numbers. Nothing is committed; the file is in `.gitignore`.

**Features.** The raw set is the five recorded sensors plus a product-type one-hot. The engineered set adds shaft power (`torque * 2*pi*rpm/60`), power against the 6 kW rated point, process-minus-air temperature gap and ratio, `wear * torque`, wear as a fraction of the observed maximum, speed against the 1500 rpm nominal, torque per 1,000 rpm, and torque per kW. Formulas live in `features.py` and are documented in `feature_notes()`.

**Model.** `HistGradientBoostingClassifier` (400 iterations, learning rate 0.06, 15 leaves, L2 1.0), fixed seed, no early stopping so the same data always gives the same model.

**Threshold.** `cost(t) = 10 * FN(t) + 1 * FP(t)`, minimised over a 0.001-step grid, with ties broken towards the higher threshold so a tie costs no extra alarms. The threshold is fitted on *inner* out-of-fold predictions inside each training fold, never on the rows it will be scored against; the deployment model is then refit on all rows with the threshold from the pooled out-of-fold predictions.

**Mode heads.** One binary classifier per failure mode, cross-validated the same way. Their outputs are independent scores, not a distribution - the brief calls them "likely mechanism" for that reason.

**Brief.** Per-row evidence: each reading's z-score against the holdout distribution, weighted by that feature's permutation cost, plus the mode scores and a recommended action per mechanism. [`docs/example_brief.md`](docs/example_brief.md) is a real one from the run (UDI 9085, flagged, and the machine did fail).

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .

pdmaint all          # download, evaluate, write reports/ and docs/figures/
pytest -q            # 76 tests, ~4 s
```

`pdmaint all` takes about 85 seconds on one core. It writes:

```
reports/results.json            every number, with the configuration that produced it
reports/results.md              the tables above, regenerated from the run
reports/cross_validation.csv    per-model CV summary
reports/sensitivity.csv         the cost-ratio sweep
reports/oof_predictions.csv     out-of-fold probabilities for all four models
reports/briefs/*.md             maintenance briefs for the highest-scoring holdout machines
artifacts/final_model.pkl       the deployment bundle (model, features, threshold)
docs/figures/*.png              the three figures
```

## CLI

```bash
pdmaint download [--force]
pdmaint all [--cost-ratio 10] [--folds 5] [--inner-folds 3] [--seed N] [--briefs 5] [--no-llm] [--json]
pdmaint brief [--top 3] [--cost-ratio 10] [--no-llm]
pdmaint predict --air 298.1 --process 308.6 --rpm 1400 --torque 60 --wear 210 --type L [--brief]
pdmaint serve [--host 127.0.0.1] [--port 8000] [--reload]
```

`pdmaint all --json` prints the whole results dictionary, which is what `reports/results.json` contains.

![pdmaint brief --top 1 on a real holdout machine](docs/demo.gif)

_The capture above is real output from `pdmaint brief --top 1`, not a mock-up._

## HTTP service

```bash
pdmaint serve            # or: uvicorn pdmaint.service:app --reload
```

`GET /health` reports whether a model is loaded and which one:

```json
{"status": "ok", "model_loaded": true, "model": "final_gbm_physics",
 "threshold": 0.086, "features": 18, "mode_heads": 5,
 "dataset": "UCI AI4I 2020 (CC BY 4.0)"}
```

`POST /predict` scores one reading and returns the decision at the fitted threshold:

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' -d '{
  "air_temperature_k": 297.2, "process_temperature_k": 307.9,
  "rotational_speed_rpm": 1326, "torque_nm": 75.4, "tool_wear_min": 172,
  "product_type": "L", "include_brief": true
}'
```

```json
{"probability": 1.0, "threshold": 0.086, "decision": "flag",
 "mode_probabilities": {"TWF": 0.00003, "HDF": 0.00002,
                        "PWF": 0.9966, "OSF": 0.9986, "RNF": 0.00003},
 "brief": "# Maintenance brief - API-REQUEST ..."}
```

The bundle carries the failure model, its feature list, its threshold and the five mode heads, so the service reports mechanism scores without loading anything else. It loads `artifacts/final_model.pkl` on first use (override with `PDM_MODEL_PATH`) and returns 503 with an instruction to run `pdmaint all` if the bundle is missing. Inputs are range-checked, so a torque of 9999 Nm is a 422 rather than a silent extrapolation.

## The LLM explainer

`explain/template.py` is the default: deterministic, offline, no dependencies. `explain/llm.py` is a real OpenAI-compatible client behind the same `Explainer` interface, and it activates only when its environment is set:

```bash
export PDM_LLM_MODEL=gpt-4o-mini            # required
export PDM_LLM_API_KEY=sk-...               # or OPENAI_API_KEY
export PDM_LLM_BASE_URL=https://api.openai.com/v1   # any compatible endpoint
```

Without those variables the pipeline records `{"explainer": "template", "llm_configured": false}` in `results.json` and states in the results file that the briefs were template-rendered. There is no offline stub that pretends to be a model: if the endpoint is configured and the call fails, `render_brief` falls back to the template and appends the error to that brief. Any `/chat/completions` endpoint works - vLLM, llama.cpp, OpenRouter, Azure's compatibility layer.

## Tests and CI

76 tests, about 4 seconds, no network: they run on a synthetic frame generated with the same failure rules as AI4I, so the expected values are checkable by hand. Coverage is behavioural rather than line-counted: checksum rejection, BOM handling, each physics formula, threshold counting and tie-breaking, nested threshold fitting, per-mode recall attribution on multi-mode rows, anomaly-score monotonicity, LLM transport with an injected fake, fallback behaviour, service validation and 503 handling, CLI parsing and an end-to-end `predict`.

`.github/workflows/ci.yml` installs the package, runs the tests, caches the dataset by digest, runs a reduced `pdmaint all --folds 3 --inner-folds 2 --briefs 1 --no-llm`, and uploads the reports.

## Layout

```
src/pdmaint/
  config.py        dataset pin, cost model, seeds, feature groups
  data.py          download, SHA-256 verification, schema checks
  features.py      physics features and the two feature sets
  model.py         final model, three baselines, the shared bundle
  thresholds.py    expected cost, grid search, nested out-of-fold fitting
  evaluation.py    CV, time-ordered holdout, per-mode heads, metrics
  sensitivity.py   cost-ratio sweep, fixed-threshold table
  brief.py         per-row evidence and brief assembly
  explain/         Explainer interface, template, OpenAI-compatible client
  pipeline.py      orchestration and report writing
  figures.py       the three README figures
  cli.py           argparse CLI
  service.py       FastAPI app (/health, /predict)
tests/             76 tests
```

About 2,600 lines of Python in `src/`, 1,000 in `tests/`.

## Data and licence

AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, dataset 601, CC BY 4.0. Matzka, S. (2020), https://doi.org/10.24432/C5HS5C. The code here is MIT.

## Limitations, and what I would do next

- **This is a pipeline validated on a simulated benchmark.** No claim is made about a real machine, and the leakage described above means the accuracy numbers should not be reused as a performance claim.
- **No drift or retraining story.** A real deployment needs input-drift monitoring, a scheduled refit, and a shadow period before the threshold changes.
- **The cost model is one number.** A real plant has different costs per failure mode and per product type; the threshold would become a small optimisation per asset class.
- **The mode heads are independent.** A joint model, or a hierarchical one that shares strength between rare modes (TWF, RNF), would be the honest way to handle the rare-mode problem rather than five separate binaries.
- **The brief is not validated with technicians.** Whether the wording helps someone on the floor is a study I have not run.
