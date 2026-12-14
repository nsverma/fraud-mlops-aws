# Screenshots

Save the evidence from Phase 12 of the step-by-step guide here, before you tear the stacks down:

| File | What it shows |
| --- | --- |
| `pipeline-graph.png` | The succeeded training pipeline with the PR-AUC gate |
| `registry.png` | Model versions with approval status and metrics |
| `evaluation.png` | `make approve` output: PR-AUC, confusion matrix, threshold |
| `drift-dashboard.png` | CloudWatch `FraudMLOps/Drift` metrics before and after the shift |
| `drift-alarm.png` | Alarm history OK → ALARM → OK |
| `auto-retrain.png` | A pipeline execution started by EventBridge |
| `blue-green.png` | Endpoint events of the blue/green update |
| `github-actions.png` | The deploy run: staging, tests, review, production |
