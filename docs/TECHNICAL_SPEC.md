# Technical specification

Current implementation: shared features (`src/features.py`), grouped baseline
training (`src/train.py`), and ordered streaming replay (`src/stream.py`).
[ASSIGNMENT.md](../ASSIGNMENT.md) is authoritative. Setup commands are in
[README.md](../README.md); measured data findings in [EDA_REPORT.md](EDA_REPORT.md);
evaluation in [MODEL_REPORT.md](MODEL_REPORT.md); verification/blockers in
[FINAL_AUDIT.md](FINAL_AUDIT.md).

## Data flow and artifact handoff

```text
Labelled CSV -> account split -> fit shared preprocessing + classifier on train
                            -> evaluate unseen-account holdout
                            -> models/risk_pipeline.joblib + evaluation.json

Stream CSV -> producer -> bounded queue -> one worker -> score/error/quarantine files
```

The worker loads the complete artifact once and opens sinks before signaling
readiness; only then does the producer read source rows. One worker preserves
order. Source IDs and label never become predictive features. Noise columns and
the supplied inconsistent hour_of_day are excluded based on EDA. No fitting or
supervised selection occurs on the stream.

The saved artifact contains preprocessing, classifier and training metadata;
evaluation.json records configuration and measured results. Keep src import paths
and pinned packages compatible. Only trusted local joblib artifacts are loaded.
The model remains fitted on training accounts, without a full-data refit.

## Shared feature API and exact schema

`src.features.RawSessionFeatureTransformer` is a scikit-learn transformer.
It accepts a Pandas DataFrame, a single record mapping, or a list of mappings.
Input order and extra columns do not affect output. Missing columns are treated
as missing fields. Duplicate input column names and unsupported top-level input
containers raise explicit errors. The replay layer separately validates schema and session IDs.
Caller-owned inputs are not modified, and DataFrame row indices are preserved.

The raw output has **78 columns: 75 numeric and 3 categorical**, in the fixed order
declared by `FEATURE_NAMES`. `get_feature_names_out()` exposes the same order.
`FEATURE_VERSION = "1"` identifies this contract.

| Family | Exact names / naming rule | Behavior |
|---|---|---|
| Original numeric values (11) | `handshake_ms`, `retry_count`, `sensor_consistency`, `session_duration_s`, `scan_duration_ms`, `visible_network_count`, `battery_level`, `storage_free_ratio`, `ram_used_ratio`, `process_count`, `step_ratio` | Finite nonnegative values; consistency/battery/storage/RAM in [0,1]; retry/network/process counts integral. Numeric strings accepted, booleans/collections rejected. |
| Numeric flags (22) | `<numeric_name>_missing`, `<numeric_name>_invalid` for all 11 inputs | Empty/None/NaN/pandas missing sentinel differs from malformed text, nonfinite numbers and range violations. Missing/invalid values become NaN. Fixed flags cover defects first seen at inference. |
| Sensor summaries (5) | `sensor_count`, `sensor_samples_total`, `sensor_variance_mean`, `sensor_variance_max`, `sensor_abs_mean` | Unweighted mean/max over sensors; sample total sums n; absolute mean averages abs(mean). Signed means are valid. |
| Sensor availability (8) | `sensor_has_<name>` for `accel,baro,grav,gyro,light,mag,prox,rot` | Fixed presence flags, independent of JSON key order. |
| Sensor status (5) | `sensor_missing`, `sensor_invalid`, `sensor_empty`, `sensor_unknown_count`, `sensor_schema_unexpected` | Distinguish missing, invalid and empty object; expose unknown sensor names and extra nested fields. |
| UTC features (5) | `utc_hour_sin`, `utc_hour_cos`, `utc_weekday_sin`, `utc_weekday_cos`, `utc_weekend` | Sine/cosine periods 24 and 7; weekday Monday=0; weekend Saturday/Sunday. Uses integer UTC hour. No wall-clock age, epoch, future aggregate or source `hour_of_day`. |
| Timestamp flags (2) | `timestamp_missing`, `timestamp_invalid` | Invalid/absent time -> five temporal features NaN. |
| Permissions (14) | `permission_count`; `permission_has_<token>` for `accounts,camera,contacts,loc.coarse,loc.fine,net.state,phone.state,sms,storage.read,wifi.state`; `permissions_missing`, `permissions_invalid`, `permission_unknown_count` | Trim, case-fold, deduplicate, ignore empty segments. Unknown tokens count toward total and unknown count without expanding schema. Non-string values -> no tokens and invalid flag. |
| Client (3) | `ua_version_major`, `ua_missing`, `ua_unknown` | Three EDA-observed GCApp layouts, case-insensitive; coarse major only. Missing/unknown -> NaN major plus flags. No exact version, format category or duplicated OS/channel features. |
| Categories (3) | `connection_type`, `os_family`, `app_build_channel` | Strip/case-fold strings; absent/invalid -> `__missing__`. Literal `unknown` remains a category. |

Sensor parsing accepts JSON text or an already-decoded dictionary. Each sensor
must contain finite numeric mean/var/n; var and n are nonnegative, n integral.
Any invalid sensor invalidates the whole payload, so truncated/partially valid
objects never masquerade as complete. JSON duplicate keys and NaN/Infinity
constants are rejected. Excessive nesting and JSON strings over 100,000 characters
fall back explicitly (a defensive implementation bound, not an assignment limit).
Unknown sensor names with valid measurements contribute to aggregates; extra
nested keys are ignored, with unexpected-schema flags/diagnostics. An empty
object has count/total/presence zero and undefined mean/max summaries as NaN.

Timezone-aware ISO strings or datetime objects are normalized to UTC, including
nonzero offsets. Invalid calendar dates, date-only and timezone-naive strings are
rejected. Missing values never use the host timezone or the current date.

`transform_with_diagnostics(X)` returns `(feature_dataframe, recovery_events)`.
Events contain batch-local zero-based record position, field, reason and event
type; no raw payloads or identifiers. `transform(X)` produces the same features
and emits each event as a JSON warning via the module logger. It does not attach
handlers or alter global logging. Replay associates batch-local positions with global source row indices. Diagnostics do not replace features
or silently suppress errors.

### Training-only fitted preprocessing

`build_preprocessor()` returns an **unfitted** sklearn Pipeline:

```text
RawSessionFeatureTransformer
  -> ColumnTransformer
       numeric: median SimpleImputer -> StandardScaler
       categorical: OneHotEncoder(handle_unknown="ignore")
```

The imputer uses `keep_empty_features=True`: a numeric column entirely absent
from the training split is retained with a zero fallback. Binary flags distinguish
fallback values from observed zero. Categories are learned only at fit; a new
category becomes an all-zero vector within that categorical block. Dense output
is appropriate for this small feature set. Final encoded names come from
`preprocessor.get_feature_names_out()` and remain fixed for that fitted artifact;
independently fitted artifacts may have different learned category vocabularies.

Preprocessing API (variables below represent caller-provided partitions/records):

```python
from src.features import build_preprocessor

preprocessor = build_preprocessor()
X_train = preprocessor.fit_transform(train_split)  # after splitting by account
X_holdout = preprocessor.transform(holdout_split)
X_one_session = preprocessor.transform(session_record)
```

Never call fit/fit_transform on holdout or streaming inputs. The API cannot infer
which dataset the caller passes; callers enforce this boundary. Tests verify that
transform does not update medians, scaler means or category vocabulary. Training embeds this preprocessor with the classifier in one saved Pipeline.
Serving uses those same fitted steps without a second feature implementation.
Unit tests use synthetic fixtures; actual training/evaluation is documented in
[MODEL_REPORT.md](MODEL_REPORT.md).


## Architecture decisions and trade-offs

| Decision | Reason and cost |
|---|---|
| Python 3.11, Pandas/NumPy/scikit-learn | Small CPU baseline with a single fitted preprocessing/classifier artifact. Package versions must match when loading serialized models. |
| Standard-library CSV replay | Incremental local input, no external service, reproducible source order. Finite file replay demonstrates continuous ingestion until EOF; optional pacing emulates arrivals. No durable broker or upstream delivery guarantee. |
| Bounded `queue.Queue`, one producer and one worker thread | Explicit backpressure, limited queued memory, simple ordered results. Default capacity 256 is configurable, not a benchmark-derived value. No parallel inference or fault isolation between processes. |
| Shared feature transformer inside fitted sklearn pipeline | Prevents training/serving drift; fit imputation, encoding and scaling on training only. Custom transformer import paths must remain stable for loading. |
| Account-grouped holdout, fixed threshold, logistic regression | Matches the assignment's unseen-account setting and keeps evaluation understandable without tuning. A single holdout has uncertainty; report class/group counts and limitations. |
| CSV scores plus JSONL errors and structured stderr logs | Inspectable local results with explicit recoverable/fatal outcomes. No database, dashboard or monitoring service is needed. |
| Relative paths, CLI configuration with documented defaults | Defaults will use supplied `data/`, `models/`, and `outputs/`. No machine-specific hostnames/credentials. Queue size/rate/output paths must be validated. No config framework needed. |
| Plain virtualenv, Makefile, exact direct/transitive pins | Minimal setup on Linux/macOS and native Windows with GNU Make. Python/Make remain explicit prerequisites; this is not a containerized runtime or hash-locked dependency supply chain. |


## Streaming execution contract

`src/stream.py` is the implementation. From a configured checkout, run `make run`
or `.venv/Scripts/python.exe -m src.stream` on Windows. This loads the committed
artifact directly; no training is required. Optional flags:

```sh
python -m src.stream --rate 20 --queue-size 64 --output outputs/scored_sessions.csv
```

Rate is a maximum number of enqueued records per second; 0 (default) means no
intentional pacing. Processing and queue waits can reduce actual throughput.
Queue capacity defaults to 256. The producer uses timed puts and cancellation;
full queues block ingestion rather than dropping rows or growing memory without
bound. One worker owns the output writers, preserving original order. EOF uses
an ordered sentinel; pending records drain before sinks close and threads join.

### Files and outcomes

All paths are configurable via `python -m src.stream --help`. Default files:

| Path | Meaning |
|---|---|
| `outputs/scored_sessions.csv` | record_index, session_id, risk_score, processing_status (`ok` or `fallback`) |
| `outputs/errors.jsonl` | Field-recovery events, global zero-based source index, session ID, field/reason and action; no full payload |
| `outputs/quarantine.jsonl` | Unscorable row outcomes: missing/blank session ID or CSV-width mismatch |
| `outputs/stream_summary.json` | Counters, completion flag, fatal errors, failed index range and unread-input status |

Files are opened in overwrite mode per run, never silently appended. A model-load
failure occurs before opening score/error sinks and may leave previous run files
in place; the new summary's complete=false is authoritative. Failed runs may
leave partial outputs. Do not interpret stale/partial score files as a successful
run. Individual records are flushed before being counted as scored/quarantined;
this is not fsync-based durability, crash recovery or exactly-once delivery.

Recoverable raw fields follow the artifact's shared feature transformer.
The worker invokes transform_with_diagnostics, the fitted ColumnTransformer,
and fitted classifier in sequence, without refitting or duplicating any feature
logic. Tests verify scores match the artifact's ordinary predict_proba path.
Runtime checks binary classes, feature version and sklearn version. Do not load
untrusted joblib files. Full cross-platform/runtime compatibility is not claimed.

Malformed JSON, missing timestamp and invalid numeric tokens become explicit
fallback features using training-fitted imputation; no arbitrary score is invented.
Unexpected inference exceptions or invalid model scores are fatal system errors,
not silently quarantined data. Quarantine is reserved for known structural row/ID
problems. Duplicate session IDs are preserved as separate records; record_index
provides per-row identity. CSV syntax corruption that prevents logical-row recovery
is fatal; CSV-width defects are recoverable via quarantine.

### Counter semantics and fatal behavior

- received: logical data rows read by producer, excluding header.
- scored: successfully written/flushed score rows; includes fallback_scored.
- quarantined: successfully written/flushed quarantine outcomes.
- failed: received rows without a completed score/quarantine after fatal cancellation.
- Successful run: received = scored + quarantined, failed = 0, complete=true.
- Fatal run: received = scored + quarantined + failed, complete=false. Because
  completed rows form an ordered prefix, failed_index_range=[start,end) identifies
  all received failed rows. It is not an inclusive upper bound.
- Unread rows after cancellation are explicitly marked not consumed, count unknown;
  the pipeline never claims it processed the whole file on failure. Startup failures
  receive zero rows. fatal_errors counts are separate from failed-record counts.
- recovery_events counts field events, not rows; several can belong to one session.

Model loading, scoring, output/error/quarantine writing and sink close failures
signal cancellation. Timed queue operations release a producer waiting on a full
queue. Fatal diagnostics and final summary are logged as JSON to stderr; the CLI
also prints the summary to stdout and exits nonzero. If the summary file itself
cannot be written, stderr/stdout still report incomplete status. Ctrl+C also
cancels ingestion and joins the worker. A hung native inference call or indefinitely
blocked operating-system I/O cannot be forcibly interrupted by a Python thread;
process supervision/timeouts are future production work.


## Limits and production alternatives

No durable offsets, automatic resume, output deduplication, distributed consumption,
fsync-based crash durability or exactly-once guarantee. File replay can pause under
backpressure; a live source might require durable buffering. A single worker keeps
the assignment implementation understandable but limits throughput and isolation.

At 100x volume, measure queue occupancy and scoring cost first; batching and
partitioned workers may suffice. Add Kafka/durable offsets and an idempotent sink
only when delivery and horizontal scaling justify them. Production also needs
schema governance, artifact integrity/signing and rollback, monitoring/alerts,
drift/calibration checks, security/access controls and agreed latency targets.
These are future improvements, not implemented assignment requirements.

Feature extraction does not certify input provenance or measurement availability
time, and has no learned extreme-outlier clipping policy. Account-disjoint
holdout is not future-time evaluation; see MODEL_REPORT for uncertainty.

Python 3.11.18 setup and full inference succeeded in fresh source snapshots.
The latest 3.11 full suite still has two Windows subprocess failures. No new
passing suite is claimed here; see FINAL_AUDIT for actual historical evidence.
