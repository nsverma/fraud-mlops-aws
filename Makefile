# Fraud MLOps on AWS - common commands. Run `make help`.
#
# Variables you can override:  make infra GITHUB_REPO=me/fraud-mlops-aws ALERT_EMAIL=me@example.com
# GITHUB_DISPATCH_TOKEN (not GITHUB_TOKEN, so a token already in your shell is never sent by accident)
PROJECT       ?= fraud-mlops
CORE_STACK    ?= $(PROJECT)-core
SERVING_STACK ?= $(PROJECT)-serving
PY            ?= python
GITHUB_REPO   ?=
ALERT_EMAIL   ?=
GITHUB_DISPATCH_TOKEN ?=
CREATE_OIDC   ?= true
AUTO_RETRAIN  ?= true
# The real Kaggle dataset. If it is not there, data and traffic fall back to synthetic transactions.
DATA_FILE     ?= data/creditcard.csv

ifneq ($(wildcard $(DATA_FILE)),)
DATA_ARGS    = --file $(DATA_FILE)
TRAFFIC_ARGS = --file $(DATA_FILE)
else
DATA_ARGS    = --generate
TRAFFIC_ARGS =
endif

export PROJECT_NAME = $(PROJECT)
export SAGEMAKER_SUPPRESS_V2_WARNING = 1

CORE_PARAMS = ProjectName=$(PROJECT) CreateGitHubOIDCProvider=$(CREATE_OIDC)
ifneq ($(strip $(GITHUB_REPO)),)
CORE_PARAMS += GitHubRepo=$(GITHUB_REPO)
endif
ifneq ($(strip $(ALERT_EMAIL)),)
CORE_PARAMS += AlertEmail=$(ALERT_EMAIL)
endif
ifneq ($(strip $(GITHUB_DISPATCH_TOKEN)),)
CORE_PARAMS += GitHubToken=$(GITHUB_DISPATCH_TOKEN)
endif

.PHONY: help install test lint infra serving data data-drift pipeline pipeline-tuning approve \
        deploy-staging test-staging deploy-prod test-prod traffic traffic-drift drift-check \
        outputs teardown clean demo-model app app-deploy app-url app-delete explore step

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install:  ## Install Python dependencies (use a virtualenv)
	$(PY) -m pip install -r requirements.txt -r requirements-dev.txt -r app/requirements.txt

test:  ## Run unit, data and pipeline-definition tests (no AWS needed)
	$(PY) -m pytest -q

lint:  ## Lint Python and CloudFormation
	ruff check .
	cfn-lint infra/*.yaml

explore:  ## Step 1: explore the raw data (data/creditcard.csv if present, else synthetic) -> reports/eda/summary.md
	$(PY) -m scripts.explore_data $(if $(wildcard $(DATA_FILE)),--file $(DATA_FILE),--generate)

STEP ?= list
step:  ## Run one step of the project locally with the real code: make step STEP=1 (1-11, all, list)
	$(PY) -m scripts.walkthrough $(STEP)

# The recipe line starts with @ so make does not echo it: CORE_PARAMS may hold the GitHub token.
infra:  ## Deploy the core stack (bucket, IAM, registry, alerts, GitHub OIDC)
	@echo "Deploying $(CORE_STACK) (GitHub repo: $(or $(GITHUB_REPO),none))"
	@aws cloudformation deploy --template-file infra/core.yaml --stack-name $(CORE_STACK) \
	  --capabilities CAPABILITY_NAMED_IAM --parameter-overrides $(CORE_PARAMS)
	@$(MAKE) --no-print-directory outputs

serving:  ## Package the Lambdas and deploy the serving + monitoring stack
	@KEY=$$($(PY) -m scripts.package_lambdas) && \
	aws cloudformation deploy --template-file infra/serving.yaml --stack-name $(SERVING_STACK) \
	  --parameter-overrides ProjectName=$(PROJECT) CoreStackName=$(CORE_STACK) LambdaCodeKey=$$KEY \
	    EnableAutoRetrain=$(AUTO_RETRAIN)

outputs:  ## Print the core stack outputs
	@aws cloudformation describe-stacks --stack-name $(CORE_STACK) \
	  --query 'Stacks[0].Outputs[].[OutputKey,OutputValue]' --output table

data:  ## Upload a data version (data/creditcard.csv if present, else synthetic)
	@echo "Data source: $(DATA_ARGS)"
	$(PY) -m scripts.upload_data $(DATA_ARGS)

data-drift:  ## Upload a drifted data version (the market shift)
	$(PY) -m scripts.upload_data $(DATA_ARGS) --drift

pipeline:  ## Upsert + run the SageMaker Pipeline and wait (~15-20 min)
	$(PY) -m src.pipeline.run_pipeline --wait

pipeline-tuning:  ## Same, with hyperparameter tuning (~30-40 min)
	$(PY) -m src.pipeline.run_pipeline --tuning --wait

approve:  ## Review metrics and approve the latest pending model version
	$(PY) -m scripts.approve_model

deploy-staging:  ## Deploy the latest approved version to the staging endpoint
	$(PY) -m scripts.deploy --stage staging

test-staging:  ## Integration + behavioural tests against staging
	$(PY) -m scripts.integration_test --stage staging

deploy-prod:  ## Deploy the latest approved version to production
	$(PY) -m scripts.deploy --stage prod

test-prod:  ## Smoke tests against production
	$(PY) -m scripts.integration_test --stage prod --smoke

traffic:  ## Send 500 normal transactions to the production API
	$(PY) -m scripts.simulate_traffic --stage prod --rows 500 $(TRAFFIC_ARGS)

# 3,000 rows so the shifted traffic dominates the 24-hour window, which also
# contains the 500 normal transactions from `make traffic`.
traffic-drift:  ## Send 3,000 shifted transactions to the production API
	$(PY) -m scripts.simulate_traffic --stage prod --rows 3000 --drift --seed 321 $(TRAFFIC_ARGS)

drift-check:  ## Run the drift monitor now
	$(PY) -m scripts.run_drift_check

demo-model:  ## Train the demo app's built-in model (data/creditcard.csv if present, else synthetic)
	$(PY) -m app.build_model $(if $(wildcard $(DATA_FILE)),--file $(DATA_FILE),--generate)

app:  ## Run the demo app at http://localhost:8501 (Ctrl+C to stop)
	$(PY) -m streamlit run app/streamlit_app.py

LIVE_MODE ?= off

app-deploy:  ## Host the demo app on AWS (ECS Express Mode, image built by CodeBuild); prints its https address
	$(PY) -m scripts.deploy_app --live-mode $(LIVE_MODE)

app-url:  ## Print the hosted demo app's address
	$(PY) -m scripts.deploy_app --url

app-delete:  ## Delete the hosted demo app from AWS (stops its charges)
	$(PY) -m scripts.deploy_app --delete

teardown:  ## Delete EVERYTHING (hosted app, endpoints, stacks, bucket contents)
	$(PY) -m scripts.teardown

clean:  ## Remove local build artefacts
	rm -rf build .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
