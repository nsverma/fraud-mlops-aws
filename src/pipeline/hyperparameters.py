"""The XGBoost settings, in a module of their own so local code can read them without the SageMaker SDK.

Used by the pipeline's training step (src/pipeline/pipeline.py), the local training test and the
demo app's model builder (app/build_model.py), so all three always train the same way.
"""

# Fixed hyperparameters for the plain training path. The tuning path searches
# around these values. Early stopping watches PR-AUC ("aucpr") on validation,
# the metric that matters when only ~0.2% of transactions are fraud.
DEFAULT_HYPERPARAMETERS = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "num_round": 400,
    "early_stopping_rounds": 30,
    "max_depth": 5,
    "eta": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1,
    "scale_pos_weight": 5,
}

# The quality gate: a model is registered only if its test PR-AUC is at least this.
# The pipeline's PrAucThreshold parameter defaults to it; you can override it per run.
PR_AUC_GATE = 0.60
