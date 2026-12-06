# Suspicious-session streaming inference

A local GeoComply take-home implementation: shared features, a logistic-regression
baseline, and ordered CSV replay through a bounded queue. The trained artifact is
included; inference never requires training. Requirements: [ASSIGNMENT.md](ASSIGNMENT.md).

**Verification limitation:** two subprocess tests failed in the Python 3.11 full
suite. The owner authorized publishing the current implementation with these
limitations disclosed; they have not been skipped or declared fixed.
See [FINAL_AUDIT.md](docs/FINAL_AUDIT.md) for evidence and blockers.

## How to run

Prerequisites: Python **3.11** with pip/venv, GNU Make, a shell and internet for
package installation; Git is needed to clone. No service, database, GPU or Docker
is required. Install Python 3.11 and GNU Make before these commands and put them
on PATH. `python --version` must report 3.11.x. Verification used Python 3.11.18
and GNU Make 4.4.1 on Windows. The artifact was originally trained on Python
3.13.1 with the same pinned packages and subsequently loaded on Python 3.11.

Clone the repository, then follow these commands:

```sh
git clone https://github.com/acesmile123/Anomaly_Detection.git geocomply-stream
cd geocomply-stream
python --version
make --version
make setup PYTHON=python
make check
make run
```

The commands also work in PowerShell if `python` resolves to 3.11. If Windows uses
the Python launcher instead, use `make setup PYTHON="py -3.11"`. On Linux/macOS,
use `make setup PYTHON=python3.11` if that is the interpreter name. All commands
run from the project root. No environment activation is necessary. Use a fresh
virtualenv; do not reuse one created with another Python version. To retain an
existing environment, pass `VENV=.venv311` to setup, check, run, test and train.

Setup creates `.venv` and installs exact pins from requirements.txt. Check prints
`No broken requirements found` and `Dependency imports OK`. Run loads the supplied
model once, replays the source to EOF, and exits 0 with a summary containing:

```json
{"complete": true, "received": 4430, "scored": 4430, "quarantined": 0, "failed": 0}
```

Output files (overwritten on each run):

| File | Content |
|---|---|
| `outputs/scored_sessions.csv` | record_index, session_id, risk_score, processing_status |
| `outputs/errors.jsonl` | Field-level recovery diagnostics with source index and session ID |
| `outputs/quarantine.jsonl` | Unscorable structural/ID record outcomes |
| `outputs/stream_summary.json` | Completion, accounting and fatal-error details |

Optional replay rate: `make run` is unpaced; direct configuration example:

```sh
.venv/Scripts/python.exe -m src.stream --rate 20 --queue-size 64
```

On Linux/macOS replace `.venv/Scripts/python.exe` with `.venv/bin/python`.
Rate 0 is unpaced; positive values cap records/sec. Queue capacity defaults to 256.
Run the same interpreter with `-m src.stream --help` for all path options.

## Features and model

One shared transformer serves training and inference:

| Raw field | Features and rationale |
|---|---|
| sensor_payload | Validated JSON; sensor presence/count, total samples, mean/max variance and absolute-mean summaries preserve signal without encoding raw strings. |
| event_ts | UTC hour/weekday sin-cos and weekend; explicit missing/invalid flags. No host-clock, future aggregates or epoch feature. |
| granted_permissions | Trimmed, case-normalized, deduplicated token count and ten observed token indicators; unknown tokens do not expand schema. |
| client_ua | Parse three observed formats into coarse major version and missing/unknown flags. Exact versions fingerprint accounts; OS/channel already have explicit columns. |

Numeric values are validated, median-imputed and StandardScaled; categorical
values are one-hot encoded with unseen categories ignored. All fitted statistics
come only from training accounts. IDs, label, noise columns and the inconsistent
source hour_of_day are excluded. Invalid fields have explicit flags and diagnostics.
Full definitions: [TECHNICAL_SPEC.md](docs/TECHNICAL_SPEC.md).

The baseline is L2 LogisticRegression, class_weight=balanced, C=1, lbfgs,
max_iter=1000. A fixed seed-42 account split uses 112 train accounts (12,366 rows)
and 28 unseen holdout accounts (3,002 rows). No account overlap, tuning or threshold
search; threshold 0.5 is fixed. The artifact remains fitted on train only.

| Holdout metric | Measured value |
|---|---:|
| Average Precision | 0.852992 |
| Trapezoidal PR-AUC | 0.852673 |
| ROC-AUC | 0.966560 |
| Precision / recall / F1 at 0.5 | 0.368421 / 0.900990 / 0.522989 |
| Confusion matrix, rows true [0,1], columns predicted [0,1] | [[2745,156],[10,91]] |

The constant-prior baseline has AP 0.033644 and ROC-AUC 0.5. AP differs from
trapezoidal PR-AUC; see [MODEL_REPORT.md](docs/MODEL_REPORT.md). Results suggest
useful ranking on this split but a substantial false-positive burden. No stream
accuracy is claimed: those labels are withheld. Scores are not proven calibrated.

**Least confident:** generalization across account populations. Six accounts
contain 583/646 positives; only one majority-positive account is held out. Earlier
EDA examined the full labelled data, so this is not an untouched exploratory
holdout. Unseen-account metrics do not guarantee future-time or production results.

## Pipeline and failures

```text
CSV producer -> bounded queue -> one inference worker -> score/error writers
```

The worker loads models/risk_pipeline.joblib once and executes its fitted feature,
column-preprocessing and classifier steps without refitting. Training writes the
complete pipeline with metadata; evaluation/configuration is models/evaluation.json.
Only load trusted artifacts; keep pinned dependencies and src import paths intact.

The queue decouples arrival and inference with bounded memory. A full queue blocks
producer ingestion; one worker preserves order. EOF drains queued records before
shutdown. Missing timestamps, bad JSON and invalid numbers use the trained fallback
policy and log diagnostics. Missing IDs or wrong CSV widths are quarantined.

Missing/corrupt/incompatible models fail startup before reading rows. Unexpected
inference, writer or error-sink failures cancel ingestion and exit nonzero; timed
queue operations release blocked waits. Partial/stale files may remain: always
check complete=true. On success received=scored+quarantined; on failure received
also includes failed. Summary identifies the failed received-index range and marks
unread input unconsumed. No arbitrary score is fabricated.

File replay avoids infrastructure overhead and demonstrates the required lifecycle.
The trade-off is no durable offsets, automatic resume, distributed fault isolation
or exactly-once guarantee. At 100x volume, measure first; batching/partitioned
workers may suffice. Add a durable broker and idempotent sink when delivery and
horizontal scaling require them. Production also needs artifact integrity/rollbacks,
schema governance, monitoring/alerts, drift/calibration checks, access controls,
latency targets and process supervision for hung native calls/I/O.
Details: [TECHNICAL_SPEC.md](docs/TECHNICAL_SPEC.md).

## Development and verification

```sh
make audit PYTHON=python
make test
make train
make clean PYTHON=python
```

Train is optional and overwrites the artifact/evaluation. Clean deletes only named
generated outputs and caches; it retains data, models, virtualenvs and unrecognized
outputs. Never run train as an inference setup step.

Milestone 4: 78 tests passed on Python 3.13.1. Milestone 5 Python 3.11 full suite:
79 passed, 2 failed with Windows subprocess CreateProcess permission errors;
those two passed in isolation from the original directory. They were not skipped
or declared fixed. [FINAL_AUDIT.md](docs/FINAL_AUDIT.md) preserves that record.
Final clean-run evidence and remaining submission tasks: [FINAL_AUDIT.md](docs/FINAL_AUDIT.md).

Final verification on 2026-12-06: a second fresh source snapshot/new Python 3.11.18
venv successfully executed the How to run sequence after prerequisites. All 4,430
rows were scored in source order; scores were finite/in-range and the model hash
was unchanged, without training. This was not a Git clone and does not resolve the
two full-suite failures. See the audit for the distinction.

## Supporting documentation

- [EDA_REPORT.md](docs/EDA_REPORT.md): reproducible dataset audit and findings.
- [MODEL_REPORT.md](docs/MODEL_REPORT.md): evaluation results and uncertainty.
- [TECHNICAL_SPEC.md](docs/TECHNICAL_SPEC.md): shared features, streaming architecture and failure contracts.
- [FINAL_AUDIT.md](docs/FINAL_AUDIT.md): requirement checklist, verification history and remaining blockers.
