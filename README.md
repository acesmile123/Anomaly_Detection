# Suspicious-session streaming inference

A local GeoComply take-home implementation: shared features, a logistic-regression
baseline, and ordered CSV replay through a bounded queue. The trained artifact is
included; inference never requires training. Requirements: [ASSIGNMENT.md](ASSIGNMENT.md).

**Verification limitation:** two subprocess tests failed in the Python 3.11 full
suite. The owner authorized publishing the current implementation with these
limitations disclosed; they have not been skipped or declared fixed.
See [FINAL_AUDIT.md](docs/FINAL_AUDIT.md) for evidence and blockers.

## How to run

Prerequisites: Python **3.11** with pip/venv, Git to clone, and internet for
package installation. No service, database, GPU or Docker is required. Python
itself is not installed by this repository: install Python 3.11 using the
[official Python installer](https://www.python.org/downloads/windows/) on Windows
if `py -3.11 --version` cannot find it. Use the commands for your operating system.
The original artifact was trained on Python 3.13.1 with the pinned packages;
setup and full inference were subsequently verified with Python 3.11.18.

### Windows PowerShell (GNU Make not required)

```powershell
git clone https://github.com/acesmile123/Anomaly_Detection.git geocomply-stream
cd geocomply-stream
py -3.11 --version
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pip check
.venv/Scripts/python.exe -m src.stream
```

If you already cloned the repo, start at `py -3.11 --version` from its root.
No activation or execution-policy changes are needed. These Python commands
perform the same environment setup and inference as the Makefile targets.

To use the Makefile on Windows without a system Make installation, install its
binary locally (optional tooling, separate from runtime dependencies):

```powershell
.venv/Scripts/python.exe -m pip install --target .tools/make gnumake==4.4.1
.tools/make/bin/make.exe --version
.tools/make/bin/make.exe check
.tools/make/bin/make.exe run
```

If Make is already on PATH, `make run` is equivalent. Cloning a Makefile does
not install GNU Make. The `.tools` folder is generated locally and ignored by Git.

### Linux Ubuntu/Debian

GNU Make is not guaranteed to be preinstalled. Install the small prerequisite
set below (requires sudo). Other Linux distributions need equivalent packages
from their package manager; do not use apt commands on non-Debian distributions.

```sh
sudo apt update
sudo apt install -y make git curl ca-certificates
make --version

git clone https://github.com/acesmile123/Anomaly_Detection.git geocomply-stream
cd geocomply-stream
```

If Python 3.11 with pip/venv is already available, use:

```sh
python3.11 --version
make setup PYTHON=python3.11
make check
make run
```

If Python 3.11 is absent, use the alternative below **instead of** the setup
block above. Ubuntu releases ship different default Python versions; installing
only `python3` does not guarantee 3.11. This pinned uv bootstrap downloads a
separate Python runtime without replacing Ubuntu's system Python:

```sh
curl -LsSf https://astral.sh/uv/0.13.13/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.11
make setup PYTHON="$(uv python find 3.11)"
make check
make run
```

uv is only an optional bootstrap tool, not an application runtime dependency.
Its Python distribution comes from python-build-standalone. References:
[uv installation](https://docs.astral.sh/uv/getting-started/installation/) and
[managed Python](https://docs.astral.sh/uv/guides/install-python/).

### WSL2 Ubuntu

Open the **Ubuntu terminal inside WSL**, not Windows PowerShell, then run the
Ubuntu/Debian instructions above unchanged. WSL Ubuntu has its own packages;
a Windows Make/Python installation does not provision the Linux environment.
For example, clone inside your Linux home directory:

```sh
cd ~
# Continue with sudo apt update and the Ubuntu steps above.
```

Create a fresh `.venv` inside WSL. Never reuse a Windows `.venv` there: Linux
uses `.venv/bin/python`, while Windows uses `.venv/Scripts/python.exe`. The
Makefile selects these paths for the host platform automatically. Once setup
is complete, both Linux Ubuntu and WSL2 Ubuntu run inference with **`make run`**.

All commands run from the project root after cloning. No activation is required.
Use a fresh virtualenv rather than one created with another Python version. To
retain an existing environment, pass `VENV=.venv311` on setup/check/run/test/train.
Windows execution has been exercised; Linux and WSL2 instructions have not been
executed in this workspace and are not claimed as verified runs.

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

## Saved reference outputs

[outputs/scored_sessions.csv](outputs/scored_sessions.csv) contains the saved
4,430 scores for inspection without rerunning. Summary/recovery logs and actual
verification evidence are also included; see [outputs/README.md](outputs/README.md).
These samples do not replace reproducibility or resolve the known failed tests.
Execution can overwrite reference outputs; use git diff to review rerun changes.
