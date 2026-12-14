# Credit card fraud detection: end-to-end MLOps on AWS

Real-time fraud scoring for card transactions. Every stage of the MLOps lifecycle
runs on AWS: versioned data, automated data checks, a SageMaker training
pipeline with a quality gate, a model registry with human approval, CI/CD
through staging to a blue/green production endpoint, drift monitoring, and
retraining that starts automatically when the live data drifts.

![Architecture](docs/architecture.png)

**Dataset:** [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
from the ULB Machine Learning Group: 284,807 European card transactions over two
days in September 2013, 492 of them fraud (0.172%). Features `V1`-`V28` are PCA
components; `Time` and `Amount` are raw; `Class` is the label.

## Highlights

| Problem | How this project handles it |
| --- | --- |
| 0.17% fraud makes accuracy meaningless | Early stopping, the quality gate and the tuning objective all use **PR-AUC** (area under the precision-recall curve) |
| Random splits leak the future into training | **Time-ordered** 70/15/15 split: train on the earliest transactions, test on the latest |
| A fixed 0.5 cut-off is arbitrary | The decision threshold is chosen on validation, stored with the model version, and read by the API at runtime |
| Training/serving skew | One standard-library `features.py` encodes transactions in the training job, the API and the drift monitor; a test proves both paths agree |
| Bad data reaching training | 8 hard data checks fail the pipeline before any training compute is spent |
| Silent model decay | Hourly PSI drift check on all 31 features; a CloudWatch alarm starts retraining through EventBridge |
| Risky releases | Integration tests on a serverless staging endpoint, a manual approval, then blue/green with automatic rollback on 5XX errors |

## Demo app

A web app you can show to anyone: [**live demo**](https://fraud-detection-sudhanshu.streamlit.app/) <!-- replace with your app's address -->

| Page | What it shows |
| --- | --- |
| Score a transaction | Pick a real transaction the model never saw (or edit one): fraud probability, the decision, and which features pushed the score (SHAP values) |
| Score a file | Upload a CSV, score every row, download the results |
| Model performance | PR-AUC, the confusion matrix and a threshold slider showing frauds caught versus customers blocked |
| Drift monitoring | PSI per feature for normal traffic and after a market change, and whether the drift alarm would fire |
| How it works | The architecture and the data |

It scores with a **built-in model** trained by the pipeline's own code (`make demo-model`), so the
public app keeps working after you tear AWS down. Switch the sidebar to **Live AWS API** to send
transactions to the deployed Lambda and SageMaker endpoint when the stacks are running and your
machine is signed in to AWS.

```bash
make demo-model     # train the built-in model from data/creditcard.csv (about a minute)
make app            # http://localhost:8501
```

Two ways to publish it:

* **On AWS** (guide Phase 15): `make app-deploy` builds the container image in AWS CodeBuild (no
  Docker needed on your machine) and runs it on
  [Amazon ECS Express Mode](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/express-service-overview.html),
  which gives it an `https://….ecs.<region>.on.aws` address behind a load balancer. It bills by the
  hour while it runs, so `make app-delete` after a demo.
* **Free** (guide Phase 14): commit `app/model/` and deploy `app/streamlit_app.py` on
  [Streamlit Community Cloud](https://share.streamlit.io) with Python 3.12.

```bash
make app-deploy                 # build the image if the code changed, deploy, print the address
make app-url                    # print the address again
make app-deploy LIVE_MODE=on    # optional: let the hosted app call your live scoring API
make app-delete                 # delete the app and everything it created
```

The hosted app uses only the built-in model unless you deploy it with `LIVE_MODE=on`, so visitors
cannot send traffic to your AWS API by default.

## Results

Fill these in from `make approve`, `make drift-check` and `make test-prod` after
your own run (Phase 12 of the step-by-step guide). Numbers below are placeholders.

| Measure | Model v1 | Model v2 (after drift) |
| --- | --- | --- |
| Test PR-AUC (random model = 0.0017) | _0.xx_ | _0.xx_ |
| Precision / recall at the stored threshold | _0.xx / 0.xx_ | _0.xx / 0.xx_ |
| Frauds caught in the test split | _x of y_ | _x of y_ |
| Decision threshold (max F1 on validation) | _0.xx_ | _0.xx_ |
| Drifted-feature share of live traffic | 0 | _~0.3 before retraining, ~0 after_ |
| p95 API latency (staging tests) | _xx ms_ | _xx ms_ |

Screenshots of the running system are in [`docs/screenshots/`](docs/screenshots/):
pipeline graph, model registry, drift dashboard and alarm history, the
automatically started retraining run, the blue/green deployment, and the
GitHub Actions deploy with its approval gate.

## Project flow

| Step | What happens | Files |
| --- | --- | --- |
| 1. Data exploration | Fraud rate, duplicates, time, amount, which features separate fraud; each finding tied to a decision | `scripts/explore_data.py` -> `reports/eda/summary.md` |
| 2. Data validation | 8 checks on every data version; the pipeline fails on bad data | `src/ml/preprocess.py`, `src/ml/features.py` |
| 3. Data preparation and features | Drop duplicates, hour of day as sine/cosine, time-ordered 70/15/15 split, drift baseline | `src/ml/preprocess.py`, `src/ml/features.py` |
| 4. Data versioning | Immutable S3 snapshots with a manifest | `scripts/upload_data.py` |
| 5. Training | XGBoost in a SageMaker Pipeline, weighted for rare fraud | `src/pipeline/pipeline.py`, `src/pipeline/hyperparameters.py` |
| 6. Evaluation and gate | PR-AUC on the test period, threshold from validation, quality gate | `src/ml/evaluate.py` |
| 7. Approval | A person approves the model version | `scripts/approve_model.py` |
| 8. Deployment | Serverless staging + tests, then blue/green production | `scripts/deploy.py`, `scripts/integration_test.py`, `infra/serving.yaml` |
| 9. Serving | Scoring API: validate, encode, score, log | `src/lambdas/inference_api.py` |
| 10. Monitoring | Hourly PSI drift check and alarm | `src/lambdas/drift_monitor.py` |
| 11. Retraining | The drift alarm restarts the pipeline (back to step 2) | `infra/serving.yaml` |
| 12. CI/CD | Tests on every PR, training and deployment workflows | `.github/workflows/` |
| 13. Demo app | Score, explain and monitor in a browser | `app/` |
| 14. Hosting on AWS | Container on ECS Express Mode | `Dockerfile`, `infra/app.yaml`, `scripts/deploy_app.py` |

Run steps 1-11 one at a time on your own computer, with the real code and no AWS account, to see what
each one does: `python -m scripts.walkthrough 1`, then `2`, up to `11` (`list` shows them all). AWS is
replaced by local stand-ins: S3 by a folder, the endpoint by the trained model, CloudWatch by the screen.

## Quickstart

Prerequisites: an AWS account where you can create IAM roles, AWS CLI v2.32+
signed in with `aws login`, Python 3.10 or newer, `make`. Full step-by-step
instructions with expected output are in the companion guide.

```bash
python -m venv .venv && source .venv/bin/activate
make install
make test                                   # 116 tests, no AWS needed

# Put the Kaggle file at data/creditcard.csv (without it, everything runs on
# synthetic transactions with the same 31 columns).
make explore                                # step 1: data exploration -> reports/eda/summary.md
make infra ALERT_EMAIL=you@example.com      # bucket, IAM, model registry, alerts
make data                                   # data version 1
make pipeline                               # validate, train, evaluate, gate, register (~20 min)
make approve                                # review PR-AUC + threshold, approve
make serving                                # scoring API + drift monitor Lambdas
make deploy-staging && make test-staging    # serverless staging + 6 integration tests
make deploy-prod && make test-prod          # real-time production endpoint

make traffic && make drift-check            # 500 normal transactions -> no drift
make data-drift                             # market shift arrives as data version 2
make traffic-drift && make drift-check      # 3,000 shifted transactions -> 7+ features drift -> alarm
make teardown                               # delete everything
```

Run `make help` to list every command.

## Score a transaction

```bash
aws lambda invoke --function-name fraud-mlops-api-prod --cli-binary-format raw-in-base64-out \
  --payload '{"transactions": [{"transaction_id": "T-1", "Time": 10800, "Amount": 1.0,
    "V1": -3.0, "V2": 2.5, "V3": -6.0, "V4": 4.5, "V5": -2.5, "V6": 0, "V7": -5.0, "V8": 0,
    "V9": -2.5, "V10": -5.5, "V11": 3.5, "V12": -6.5, "V13": 0, "V14": -7.5, "V15": 0,
    "V16": -4.0, "V17": -6.5, "V18": -2.0, "V19": 0, "V20": 0, "V21": 0, "V22": 0,
    "V23": 0, "V24": 0, "V25": 0, "V26": 0, "V27": 0, "V28": 0}]}' out.json && cat out.json
```

The response holds `fraud_probability`, `is_fraud` (at the deployed model's
threshold), `decision_threshold` and `model_version`.

## CI/CD with GitHub Actions

| Workflow | Trigger | What it does |
| --- | --- | --- |
| `ci.yml` | every PR and push | ruff, cfn-lint, pytest |
| `train.yml` | push to `main` touching `src/ml`, `src/pipeline` | tests, then runs the SageMaker Pipeline |
| `deploy.yml` | model approved in the registry, or manual | staging, integration tests, manual approval, prod, smoke tests |

Setup: use a **public** repo (required reviewers on environments need one on
GitHub Free, Pro and Team), then
`make infra GITHUB_REPO=owner/repo GITHUB_DISPATCH_TOKEN=github_pat_...`, add the
repo variables `AWS_ROLE_ARN` (stack output `GitHubActionsRoleArn`) and
`AWS_REGION`, and create the `staging` and `production` environments with you as
the production reviewer.

## Repository layout

```
infra/core.yaml               bucket, IAM, model package group, SNS, GitHub OIDC, EventBridge rules
infra/serving.yaml            scoring API Lambdas, drift monitor, drift alarm, retrain rule
infra/app.yaml                demo app hosting: ECR, CodeBuild image build, ECS Express Mode service
Dockerfile                    the demo app's container image (only the files the app needs)
src/ml/features.py            feature contract shared by training, the API and the drift monitor
src/ml/preprocess.py          Processing job: data checks, cleaning, encoding, time split, baseline
src/ml/evaluate.py            Processing job: PR-AUC, threshold on validation, test metrics
src/pipeline/pipeline.py      SageMaker Pipeline definition (SDK v2)
src/pipeline/hyperparameters.py  XGBoost settings shared by the pipeline, tests and demo app
src/lambdas/inference_api.py  transactions -> features -> endpoint -> scores + logs
src/lambdas/drift_monitor.py  hourly PSI drift check -> CloudWatch metrics
scripts/explore_data.py       step 1: data exploration report (make explore)
scripts/walkthrough.py        runs steps 1-11 locally, one at a time, with the real code
scripts/                      data upload, approval, deployment, tests, traffic, teardown
scripts/deploy_app.py         hosts the demo app on AWS (make app-deploy / app-url / app-delete)
app/streamlit_app.py          demo app: score, explain, batch, model performance, drift
app/demo_core.py              the app's logic (built-in model or live AWS API)
app/build_model.py            trains the app's built-in model with the pipeline's recipe
app/model/                    the built-in model and sample data (commit it to publish the app)
docs/                         architecture diagram (svg, png) and the script that draws it
reports/eda/                  the data exploration report and its tables (aggregates only)
tests/                        116 offline tests (moto fakes AWS, Streamlit AppTest)
.github/workflows/            ci, train, deploy
```

## Cost

Usage for one full walkthrough with the real dataset, to multiply by the
[SageMaker pricing](https://aws.amazon.com/sagemaker/ai/pricing/) for your region:
about 0.5 instance-hours of `ml.m5.large` per pipeline run, serverless staging
(seconds of inference), and 24 instance-hours of `ml.t2.medium` per day the
production endpoint exists. The demo app hosted on AWS adds Fargate (0.5 vCPU, 1 GB) and an
Application Load Balancer for every hour it runs, plus a few cents per image build.
**Run `make teardown` when you finish** (it deletes the hosted app too).

## Notes

* SageMaker Model Monitor stopped accepting new customers on 30 July 2026, so
  drift detection here is self-built: request logs in S3 and PSI in a Lambda.
* The SageMaker Python SDK is pinned to v2 (`sagemaker<3`, maintained until
  5 July 2027). Only `src/pipeline/` uses it; everything else uses boto3.
* The dataset is licensed under the Database Contents License (DbCL) v1.0. It is
  not stored in this repository; `data/` is git-ignored.
