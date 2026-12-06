# Baseline training and held-out evaluation

This report covers the trained baseline and held-out evaluation. Streaming
behavior is documented in [TECHNICAL_SPEC.md](TECHNICAL_SPEC.md).
Machine-readable metrics, configuration, versions, input/feature hashes and exact
account membership are in [models/evaluation.json](../models/evaluation.json).
The single serialized deliverable is [risk_pipeline.joblib](../models/risk_pipeline.joblib).

## Reproduce

After installing pinned dependencies, from the project root:

```sh
make train
make test
```

Direct Windows commands using the existing virtual environment:

```powershell
.venv/Scripts/python.exe -m src.train
.venv/Scripts/python.exe -m pytest -q tests --tb=short
```

Training overwrites `models/risk_pipeline.joblib`, `models/evaluation.json` and
`outputs/training_recoveries.jsonl`. Run `python -m src.train --help` for path
options. JSON completion output goes to stdout; field-recovery diagnostics go to
the log file. The stream CSV is never opened by the training code or model tests.

## Methodology fixed before evaluation

- One GroupShuffleSplit, seed 42, holding out 20% of accounts. No seed search,
  hyperparameter search or metric-driven feature changes.
- Both classes must occur in each partition; an invalid split fails explicitly
  instead of silently searching for a favorable seed.
- Train: 12,366 sessions, 112 accounts, 545 positives (4.4072%); 41 accounts have
  positives, including 5 accounts whose positive rate exceeds 50%.
- Holdout: 3,002 sessions, 28 unseen accounts, 101 positives (3.3644%); 13 accounts
  have positives, including only 1 majority-positive account. Account overlap: 0.
- The entire Milestone 2 preprocessing pipeline is fitted inside the classifier
  pipeline on the training partition only. Labels are removed from inputs; IDs
  are ignored by the shared transformer. Tests independently reconcile saved
  imputer medians with raw features from precisely those training accounts.
- LogisticRegression: L2, C=1, lbfgs, max_iter=1000, class_weight='balanced'. Class
  weights use training-class frequencies to give the minority class more weight.
  ConvergenceWarning is treated as an error, not ignored.
- Decision threshold is fixed at 0.5 before evaluation. There is no validation
  set because no threshold/hyperparameter selection is performed. Any future
  selection must use separate validation accounts, not this holdout.
- DummyClassifier(strategy='prior') predicts the training prevalence for every
  session; this is the no-feature ranking baseline.

## Actual results

| Held-out metric | Logistic regression | Prior baseline |
|---|---:|---:|
| Average Precision (primary) | 0.852992 | 0.033644 |
| Trapezoidal PR-AUC | 0.852673 | 0.516822 |
| ROC-AUC | 0.966560 | 0.500000 |
| Precision at 0.5 | 0.368421 | 0 |
| Recall at 0.5 | 0.900990 | 0 |
| F1 at 0.5 | 0.522989 | 0 |

Average Precision and trapezoidal PR-AUC use different integration conventions.
For a constant score, the interpolated PR curve has only a few points and its
trapezoidal area can look misleadingly large; use AP and its prevalence baseline
for the primary comparison. Undefined threshold precision is reported as zero.

Confusion matrix (rows actual [normal, suspicious], columns predicted
[normal, suspicious]):

```text
                   predicted normal  predicted suspicious
actual normal             2745                 156
actual suspicious           10                  91
```

The model detects 91/101 suspicious sessions, while 156 normal sessions are
flagged. This is a high-recall baseline with a material false-positive burden.
Threshold/class weights were not changed after observing this result.

## Artifact and independent-process smoke test

The saved object is one sklearn Pipeline: shared preprocessing then classifier.
It directly supports `predict_proba(raw_sessions)[:, 1]`; classes are [0,1].
It includes `training_metadata_` with evaluation/configuration and account split.
It was trained on the training partition only, with no full-data refit. Thus the
saved model is exactly the model evaluated, and held-out accounts stay unseen.

Tests load the delivered artifact in a separate Python process, select five
sessions from unseen holdout accounts, and assert all probabilities are finite
and within [0,1]. No retraining is needed to load/use this artifact. Run from the
repository root so `src.features` is importable. Only deserialize trusted joblib
artifacts; matching pinned dependencies and stable module paths are required.

## Interpretation, uncertainty and limits

Results suggest useful ranking on this particular unseen-account partition;
they are not a guarantee of stream performance. Class-weighted probabilities
are risk scores, not demonstrated calibrated probabilities. Stream labels are
unavailable, so no stream accuracy is claimed.

The least confident aspect is the stability across different account populations:
90.25% of all labelled positives belong to just six accounts, and this holdout
contains only one of the six. Session rows are correlated within accounts; a
large session count does not imply many independent suspicious populations.
This split is account-based, not a future-time evaluation. Synthetic provenance
and feature availability timing also limit conclusions.

Earlier EDA examined the full labelled dataset before splitting, so this is not
a pristine holdout untouched by exploratory feature decisions. That limitation
cannot be undone. Features and settings were fixed for this training milestone;
no tuning against held-out outcomes was performed. A later independent labelled
cohort would give stronger evidence. More robust grouped evaluation and
calibration are potential future work, not implemented results.

The artifact was built and tested with Python 3.13.1 and the pinned packages;
Python 3.11 is the target runtime. Subsequent clean source-snapshot setup and full
inference succeeded on Python 3.11.18, but the full suite has two unresolved
Windows subprocess failures. See [FINAL_AUDIT.md](FINAL_AUDIT.md); a complete
clean-clone verification is not claimed.
