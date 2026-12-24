# Telco Customer Churn Prediction

**End-to-end Machine Learning and MLOps pipeline for retention-oriented churn detection in telecommunications**

[![CI](https://github.com/nadasd/telco-customer-churn-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/nadasd/telco-customer-churn-ml/actions/workflows/ci.yml)
[![Pipeline Smoke](https://github.com/nadasd/telco-customer-churn-ml/actions/workflows/pipeline-smoke.yml/badge.svg)](https://github.com/nadasd/telco-customer-churn-ml/actions/workflows/pipeline-smoke.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-FF6600)
![MLflow](https://img.shields.io/badge/MLOps-MLflow-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Containers-Docker-2496ED?logo=docker&logoColor=white)

## Project Overview

This project delivers a reproducible ML system that estimates the probability of customer churn from 19 account, service, and billing attributes. It covers the complete path from raw telecom data to a validated prediction service: data contracts, leakage-aware splitting, preprocessing, hyperparameter optimization, business-aligned threshold selection, experiment tracking, model packaging, REST inference, an interactive interface, automated tests, and containerized execution.

The maintained pipeline trains an XGBoost classifier and packages cleaning, preprocessing, inference, and the selected decision threshold into a single MLflow `pyfunc` artifact. A FastAPI service and Gradio application consume the same versioned artifact, reducing training-serving skew.


## Business Problem & Objectives

Customer churn is a high-impact challenge for telecom operators: once a customer has left, reacquisition is usually more expensive than a timely and relevant retention action. The modeling objective is therefore not limited to maximizing overall accuracy. It is to identify as many at-risk customers as possible while keeping the retention audience sufficiently precise to remain actionable.

The project implements this objective explicitly:

- **Primary objective:** maximize churn recall to reduce missed at-risk customers.
- **Operational constraint:** require at least 40% precision during threshold selection.
- **Decision policy:** select the threshold on the validation set, then report final performance once on the untouched test set.
- **Serving output:** return both a churn score and a threshold-based binary decision.

This makes the classification threshold a business control: it can reflect the relative cost of a missed churner versus the cost of contacting a customer who would have stayed.


## Key Features

| Capability | Implementation |
| --- | --- |
| Data quality | Great Expectations checks required columns, nulls, categorical domains, target values, and numeric ranges |
| Reproducible splitting | Deterministic, stratified 70% train / 15% validation / 15% test split with seed 42 |
| Leakage control | Preprocessing is fitted on training data; threshold selection uses validation data; test data is reserved for final evaluation |
| Feature processing | Numeric standardization and one-hot encoding with safe handling of unseen categories |
| Model optimization | 100 Optuna TPE trials with five-fold cross-validation and recall as the optimization objective |
| Decision strategy | Validation search from 0.05 to 0.50 in 0.01 increments, maximizing recall under a minimum precision constraint |
| Model governance | Explicit acceptance gate for precision, recall, F1, and train-test F1 gap |
| Experiment tracking | MLflow parameters, split metrics, CV stability, data hash, Git commit, plots, artifacts, and model registration |
| Inference contract | Self-contained MLflow model with a 19-feature schema, signature, runtime metadata, threshold, and reference output |
| Application layer | Validated FastAPI endpoints plus a Gradio interface backed by the API |
| Delivery | Docker Compose orchestration, health checks, pytest coverage, and three GitHub Actions workflows |

## System Architecture


```mermaid
flowchart LR
    A[Raw Telco CSV] --> B[Cleaning]
    B --> C[Great Expectations data contract]
    C --> D[Stratified split: 70 / 15 / 15]
    D --> E[Train-fitted preprocessing]
    E --> F[Optuna + 5-fold recall CV]
    F --> G[XGBoost classifier]
    G --> H[Validation threshold selection]
    H --> I[Test evaluation + acceptance gate]
    I --> J[MLflow tracking + model registry]
    J --> K[Versioned MLflow artifact]
    K --> L[FastAPI]
    L --> M[Gradio UI]
    L --> N[REST clients]
    L --> O[GET /metrics]
    O --> P[Prometheus scraping]
    P --> Q[Grafana visualization]
```

The versioned artifact contains the raw-input cleaner, fitted feature transformer, trained classifier, decision threshold, schema, model signature, dependency specification, and evaluation metadata. The API can therefore load `model/` directly without requiring a live tracking server for inference.


## Technology Stack

| Layer | Technologies |
| --- | --- |
| Language and data | Python 3.12, pandas, NumPy |
| Machine learning | scikit-learn, XGBoost |
| Optimization | Optuna, stratified cross-validation |
| Data validation | Great Expectations |
| Experiment management | MLflow Tracking and Model Registry |
| API and contracts | FastAPI, Pydantic, Uvicorn |
| User interface | Gradio |
| Quality engineering | pytest, FastAPI TestClient |
| Monitoring | Prometheus, Grafana |
| Performance testing | Apache JMeter |
| Packaging and orchestration | Docker, Docker Compose |
| Continuous integration | GitHub Actions |

## Machine Learning Pipeline

1. **Load and clean** — reads the canonical Telco CSV, normalizes names and categorical values, removes the customer identifier, converts `TotalCharges`, handles blanks, and encodes the target.
2. **Validate the data contract** — checks the 20 cleaned columns, missing values, allowed service categories, binary fields, tenure range, and non-negative charges. The pipeline stops on validation failure.
3. **Create isolated data splits** — produces deterministic and stratified train, validation, and test partitions.
4. **Build preprocessing** — standardizes numeric variables and one-hot encodes categorical variables with safe handling of unknown categories.
5. **Optimize XGBoost** — searches seven hyperparameters with a seeded TPE sampler and five-fold recall scoring.
6. **Assess CV stability** — records the mean and standard deviation of cross-validation recall for the selected configuration.
7. **Train the final estimator** — fits preprocessing and XGBoost on the training partition only.
8. **Select the operating threshold** — chooses the validation threshold with the highest recall among candidates meeting the precision floor; F1 breaks recall ties.
9. **Evaluate and gate** — computes train, validation, and test metrics, generalization gaps, confusion matrix data, ROC-AUC, and PR-AUC before model export.
10. **Package and register** — logs an MLflow `pyfunc` artifact with an explicit model signature and registers it as `TelcoChurnXGBoost`.

All training controls are centralized in [`configs/training.toml`](configs/training.toml), including random seeds, split proportions, search space, threshold policy, MLflow names, and acceptance criteria.


## Model Performance & Evaluation

The following values describe the packaged deployment artifact, **MLflow registry version 4** of `TelcoChurnXGBoost`, identified in [`model/registered_model_meta`](model/registered_model_meta). They match its [`model/MLmodel`](model/MLmodel) metadata and the held-out test evaluation recorded in MLflow. New training runs create separate registry versions; local inference uses the committed `model/` artifact until it is explicitly replaced.

| Metric | Test result | Interpretation |
| --- | ---: | --- |
| **Recall** | **91.46%** | Captures 257 of the 281 churners in the test set |
| **Precision** | **40.60%** | More than two in five retention targets are true churners |
| **F1-score** | **56.24%** | Harmonic balance at the recall-oriented operating point |
| ROC-AUC | 83.76% | Ranking quality across all classification thresholds |
| Average precision (logged as PR-AUC) | 66.50% | Precision-recall quality for the positive churn class |
| Accuracy | 62.16% | Overall correctness at the selected operating point |
| **Decision threshold** | **0.10** | Converts predicted churn probability into the intervention decision |

### Confusion matrix at threshold 0.10

| Actual / Predicted | Stay | Churn | Total |
| --- | ---: | ---: | ---: |
| Stay | 400 | 376 | 776 |
| Churn | 24 | 257 | 281 |
| **Total** | **424** | **633** | **1,057** |

The lower threshold deliberately expands the retention audience to protect recall. On unseen test data, the model misses only 24 churners while identifying 257. The resulting false positives are the explicit cost of a high-coverage retention strategy; the validation-time precision floor prevents the candidate list from becoming indiscriminately broad.

The pipeline also applies the following model acceptance rules before exporting and registering the artifact:

| Gate | Required value |
| --- | ---: |
| Precision | ≥ 0.40 |
| Recall | ≥ 0.85 |
| F1-score | ≥ 0.50 |
| Train-test F1 gap | ≤ 0.10 |


## MLOps & Deployment

### Experiment tracking and reproducibility

Each MLflow run records:

- Optuna parameters, seed, trial count, CV setup, and selected threshold;
- train, validation, and test metrics, including confusion-matrix counts and predicted-positive rate;
- cross-validation mean and standard deviation plus train-validation-test generalization gaps;
- dataset dimensions, SHA-256 fingerprint, source path, and Git commit;
- test confusion matrix, ROC curve, precision-recall curve, validation threshold curve, and a JSON metrics summary;
- model signature, raw feature schema, input example, dependency environment, runtime versions, and artifact version.

The committed `model/` directory is a directly loadable MLflow artifact. Its inference pipeline validates and orders all 19 raw fields, applies the same cleaning and preprocessing used during training, then returns `churn_probability` and `churn_prediction`.

### API contract

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Service metadata and documentation link |
| `GET` | `/health` | Model loading and readiness check |
| `POST` | `/predict` | Validated single-customer churn inference |
| `GET` | `/metrics` | Prometheus metrics for API requests and process resources |
| `GET` | `/docs` | Interactive OpenAPI / Swagger documentation |

Pydantic rejects missing fields, unknown fields, invalid service categories, and out-of-range numeric values before inference.

### Containerized services

| Service | Port | Role |
| --- | ---: | --- |
| MLflow | 5000 | Local tracking server, SQLite backend, artifact store, and registry |
| FastAPI | 8000 | Prediction API loading the MLflow registry alias |
| Gradio | 7860 | Interactive client communicating with FastAPI |
| Prometheus | 9090 | Scrapes the API `/metrics` endpoint; bound to localhost |
| Grafana | 3000 | Metrics visualization; bound to localhost |

Docker Compose defines service environment variables, API and MLflow health checks, and dependency-aware startup. The Compose API loads the `TelcoChurnXGBoost@champion` registry alias from MLflow; the standalone API command below defaults to the packaged `model/` artifact.

### Monitoring

FastAPI exposes Prometheus metrics at `/metrics`. Prometheus scrapes `api:8000/metrics` every 15 seconds. Grafana provisions Prometheus at `http://prometheus:9090` as its default datasource. In Grafana, a dashboard can plot request count, error rate, request rate, P95 request latency, API process CPU usage, and resident memory (RAM) from the collected metrics. The repository provisions the datasource only; it does not include a dashboard definition, so dashboard panels must be created in Grafana.

### Performance testing

The official [TP plan](tests/performance/telco_churn_tp.jmx) sends JSON `POST /predict` requests to the champion API on port 8000. With Java 21 and Apache JMeter 5.6.3 on your PATH, run this from the repository root using fresh output paths.

```bash
jmeter -n -t tests/performance/telco_churn_tp.jmx -l tp.jtl -e -o tp-html
```

The workload uses 20 virtual users, a 5-second ramp-up and 10 iterations per user. CI requires exactly 200 samples, HTTP 200 for successful requests, **P95 <= 500 ms** (nearest rank, sample 190 in ascending order) and **errors <= 1%** (at most two). These are acceptance criteria. Confirm the result in the run's `jmeter-performance` artifact. Exploratory load and sustained benchmarks use different workloads.

### Automated validation and CI

[`ci.yml`](.github/workflows/ci.yml) runs on pushes and pull requests targeting `main`, `deploy/railway` or `finalize-mlops`. The first two jobs run in parallel. Each subsequent job requires its predecessors to succeed.

| Job | Depends on | Checks and outputs |
| --- | --- | --- |
| `quality` | None | Validates the TP plan and Compose, checks Python syntax, Ruff and Black, builds API and UI images. |
| `tests` | None | Runs pytest against the packaged model, excluding the pipeline smoke test, and uploads `coverage-report`. |
| `sonarqube` | `quality`, `tests` | Downloads coverage, scans the project and waits for the SonarQube Cloud quality gate. |
| `training` | `sonarqube` | Verifies the pinned dataset, trains in an isolated MLflow registry, checks acceptance, promotion and commit identity, then uploads `trained-mlflow-model` with the database, artifacts and manifest. |
| `performance` | `training` | Restores that snapshot, starts MLflow and FastAPI, checks the configured alias and registry against the manifest and training run, enforces the TP limits, uploads JTL, HTML and summary evidence when generated, and tears down Compose. |

Configure the SonarQube Cloud project and organization in `sonar-project.properties` and store **`SONAR_TOKEN`** as a GitHub Actions secret with analysis rights. Runs without access to this secret (including most fork PRs) can stop at the scan. The Ubuntu runners need Docker Compose with `--wait`, Python 3.12, Java 21, curl, jq and network access to dependency, image, dataset, Sonar and JMeter hosts. CI supplies its own temporary Grafana password for Compose interpolation.

#### Additional workflows and test coverage

- `pipeline-smoke.yml` executes the real training orchestration with a lightweight Optuna configuration, verifies MLflow provenance, reloads the serialized artifact, and checks its prediction contract.
- `pipeline-validation.yml` runs the full configured training on manual dispatch, downloads the reference IBM dataset at a pinned revision, verifies its SHA-256 checksum, and starts an isolated MLflow server on the runner.
- The test suite covers cleaning, Great Expectations validation, split integrity and determinism, preprocessing, threshold logic, evaluation metrics, MLflow serialization, API behavior, artifact/API parity, UI integration, and end-to-end orchestration.


## Project Structure

```text
telco-customer-churn-ml/
├── .github/workflows/       # CI and pipeline validation workflows
├── configs/training.toml    # Training and acceptance configuration
├── data/                    # Local data, excluded from Git
├── docs/architecture.md     # Deployment architecture notes
├── gx/                      # Great Expectations configuration
├── model/                   # Versioned MLflow model artifact
├── grafana/provisioning/    # Grafana Prometheus datasource
├── notebooks/archive/       # Historical EDA and experiments
├── scripts/run_pipeline.py  # End-to-end training orchestration
├── src/
│   ├── api/                 # FastAPI schemas, service, and endpoints
│   ├── ui/                  # Gradio application
│   ├── clean.py             # Canonical data cleaning
│   ├── validate_data.py     # Data quality contract
│   ├── preprocess.py        # Feature transformation
│   ├── tune.py              # Optuna search
│   ├── train.py             # Final model fitting
│   ├── select_threshold.py  # Business-aligned decision policy
│   ├── evaluate.py          # Classification and ranking metrics
│   ├── model_validation.py  # Diagnostics and CV stability
│   ├── model_acceptance.py  # Promotion gate
│   └── model_artifact.py    # MLflow inference model
├── tests/                   # Unit, integration, contract, and smoke tests
│   └── performance/         # Official JMeter TP plan
├── Dockerfile               # FastAPI image
├── Dockerfile.mlflow        # MLflow image
├── Dockerfile.ui            # Gradio image
├── compose.yaml             # Local service orchestration
├── prometheus.yml           # API metrics scrape configuration
├── .env.example             # Example local environment variables
└── requirements*.txt        # Runtime, test, and UI dependencies
```


## Getting Started

### 1. Clone and install

**Prerequisites:** Git, Python 3.12, and optionally Docker with Docker Compose.

```bash
git clone https://github.com/nadasd/telco-customer-churn-ml.git
cd telco-customer-churn-ml
python -m venv .venv
```

Activate the environment:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
./.venv/Scripts/Activate.ps1
```

Install the standalone API dependencies in the activated environment.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For tests and the optional local Gradio UI, also run `python -m pip install -r requirements-dev.txt -r requirements-ui.txt`. For standalone inference, skip directly to step 4. Steps 2 and 3 cover host training. For Compose, follow step 5 instead of starting a host MLflow server.

### 2. Add the dataset

Download the [reference IBM Telco Customer Churn CSV](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/d5371f5d83a446ad5673cbcca3b814b926491f8a/data/Telco-Customer-Churn.csv) and save it at the configured location:

```text
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

The expected raw schema contains `customerID`, the 19 model features, and the `Churn` target. Data and locally generated MLflow state are intentionally excluded from Git.

### 3. Train and register the model

Start the local MLflow server in the first terminal:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000
```

Run the complete training pipeline from a second activated terminal:

```bash
python scripts/run_pipeline.py
```

MLflow experiments and registered models are available at [http://127.0.0.1:5000](http://127.0.0.1:5000).


### 4. Run the packaged model locally

Run from the repository root after step 1. With `MODEL_URI` unset, FastAPI loads the packaged `model/` directory. No dataset, training or running MLflow server is required. To override a previous registry setting, use `export MODEL_URI=model` (Bash) or `$env:MODEL_URI = "model"` (PowerShell). Uvicorn does not automatically load `.env.example`.

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

The host must allow Python to load XGBoost's native library. If Windows application control blocks `xgboost.dll` (WinError 4551), an alternative on machines with Docker Desktop and Linux containers is to run the standalone API image. This also uses the packaged artifact and one worker by default.

```bash
docker build -t telco-churn-api:standalone .
docker run -p 127.0.0.1:8000:8000 telco-churn-api:standalone
```

Startup loads the model and runs a warm-up prediction when an input example exists. Missing or invalid artifacts prevent startup. To use a registry explicitly, set `MLFLOW_TRACKING_URI=http://127.0.0.1:5000` and `MODEL_URI=models:/TelcoChurnXGBoost@champion` in the shell before starting Uvicorn.

From a second terminal at the repository root, run `python` and paste this example to send the packaged 19-field customer record.

```python
import json
from pathlib import Path
from urllib.request import Request, urlopen

base = "http://127.0.0.1:8000"
print(json.load(urlopen(base + "/health", timeout=15)))
example = json.loads(Path("model/input_example.json").read_text(encoding="utf-8"))
customer = dict(zip(example["columns"], example["data"][0], strict=True))
request = Request(base + "/predict", data=json.dumps(customer).encode(),
                  headers={"Content-Type": "application/json"})
print(json.load(urlopen(request, timeout=15)))
```

`/predict` returns `churn_probability`, `churn_prediction` and the configured `model_uri`. [Readiness](http://127.0.0.1:8000/health) reports `status`, `model_loaded`, `model_uri`, `source`, `run_id` and `model_id`. For a local artifact, `source` is `local` and the registry fields are null. For a verified registry version, `source` is `registry` and `registered_model_name` and `registered_model_version` identify the loaded version. Alias changes can take five seconds to appear per worker. Predictions are computed for every request.

Explore [Swagger](http://127.0.0.1:8000/docs) and [metrics](http://127.0.0.1:8000/metrics). To start the optional local UI, run `python -m src.ui.app` in another activated terminal and open [Gradio](http://127.0.0.1:7860).

The API Docker image also serves [Gradio at /ui/](http://127.0.0.1:8000/ui/) through `src.api.web:app`. The [Azure interface](https://ca-telco-churn-mlops.icysmoke-4c10735f.belgiumcentral.azurecontainerapps.io/ui/) uses the same form. Its callback posts all 19 fields to the API inside the container, so the loaded model and decision threshold are shared. After scale-to-zero the first page load can take longer.

### 5. Run with Docker Compose

**1. Configure the environment.** Use Docker Compose v2 with `--wait`. Stop host processes occupying ports 5000, 8000, 7860, 9090 or 3000. Set `GRAFANA_ADMIN_PASSWORD` to a private value in the Git-ignored root `.env` file, even for MLflow-only commands. Keep credentials out of version control. Compose explicitly sets the API to `models:/TelcoChurnXGBoost@champion` at `http://mlflow:5000`. Keep the default single worker for process-local Prometheus metrics.

**2. Prepare bind mounts before starting Compose.** The root `mlflow.db` must be a file and `mlartifacts/` a directory. For restoration, place both from the same trusted `trained-mlflow-model` snapshot in a fresh checkout while MLflow is stopped. Preserve the artifact tree and keep `training-manifest.json` for verification. For a new registry, initialize the paths as follows.

```bash
# Linux / macOS
test ! -e mlflow.db && touch mlflow.db
test -f mlflow.db && mkdir -p mlartifacts
```

```powershell
# Windows PowerShell
if (!(Test-Path mlflow.db)) { New-Item -ItemType File -Path mlflow.db }
if (!(Test-Path mlflow.db -PathType Leaf)) { throw "mlflow.db must be a file" }
New-Item -ItemType Directory -Path mlartifacts -Force
```

**3. Start only MLflow.**

```bash
docker compose config -q
docker compose up -d --build --wait mlflow
```

**4. Establish a champion.** An empty database contains **no champion**. For a new registry, add the dataset from step 2 and run the following in the activated host environment. Set `MLFLOW_TRACKING_URI` to `http://127.0.0.1:5000` if overriding another server.

```bash
python scripts/run_pipeline.py
```

For a restored snapshot, skip training. In either case, check [MLflow](http://127.0.0.1:5000) for the `champion` alias on `TelcoChurnXGBoost`. For a restore, compare the version and run ID with the manifest. Do not proceed without a promoted model and its matching artifacts.

**5. Start the remaining services.**

```bash
docker compose up -d --build --wait api ui prometheus grafana
docker compose ps
```

Check [API readiness](http://127.0.0.1:8000/health) against the registry version and run ID. Open [Gradio](http://127.0.0.1:7860), [Prometheus targets](http://127.0.0.1:9090/targets) and [Grafana](http://127.0.0.1:3000) (user `admin`). Stop the stack with `docker compose down`.

### 6. Run the tests

Run the same standard suite used by CI against the committed model:

```bash
# Linux / macOS
TELCO_MODEL_URI=model ./.venv/bin/python -m pytest -v --ignore=tests/integration/test_pipeline_smoke.py
```

```powershell
# Windows PowerShell
$env:TELCO_MODEL_URI = 'model'
.\.venv\Scripts\python.exe -m pytest -v --ignore=tests/integration/test_pipeline_smoke.py
```

Run the real orchestration smoke test separately:

```bash
./.venv/bin/python -m pytest tests/integration/test_pipeline_smoke.py -v -s
```

```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe -m pytest tests/integration/test_pipeline_smoke.py -v -s
```

## Technical Highlights

- **Business-aligned modeling:** recall is optimized under a measurable precision constraint instead of relying on the default 0.50 threshold.
- **Sound evaluation design:** tuning, threshold selection, and final reporting use distinct train, validation, and test responsibilities.
- **Training-serving consistency:** the deployable artifact owns cleaning, feature transformation, classifier inference, schema validation, and decision policy.
- **Traceable experimentation:** dataset fingerprint, source revision, configuration, metrics, diagnostics, and runtime versions are retained with each run.
- **Quality gates:** data validation and model acceptance stop the pipeline before an unsuitable artifact is promoted.
- **Service-oriented delivery:** typed REST inference, interactive UI, health checks, containers, contract tests, and CI demonstrate the full ML engineering lifecycle.

## Author

**Nada Sadraoui**<br>
AI & Data Engineering Student<br>
[GitHub](https://github.com/nadasd)
