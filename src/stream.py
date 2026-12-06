"""Ordered file replay with bounded backpressure. Run: python -m src.stream."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import queue
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import joblib
import sklearn

from src.features import CATEGORICAL_FEATURES, FEATURE_VERSION, NUMERIC_INPUTS

LOGGER = logging.getLogger(__name__)
END = object()
REQUIRED = {"session_id", "account_id", "event_ts", "sensor_payload", "granted_permissions",
            "client_ua", *NUMERIC_INPUTS, *CATEGORICAL_FEATURES}


def write_json(sink, event: dict) -> None:
    sink.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
    sink.flush()


def score_record(model, record: dict) -> tuple[float, list[dict]]:
    """Execute the artifact's fitted steps, exposing raw diagnostics without refit."""
    preprocessing = model.named_steps["preprocessing"]
    features, events = preprocessing.named_steps["features"].transform_with_diagnostics(record)
    matrix = preprocessing.named_steps["columns"].transform(features)
    scores = model.named_steps["classifier"].predict_proba(matrix)
    score = float(scores[0, list(model.classes_).index(1)])
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Model produced an invalid risk score")
    return score, events


def replay(input_path: Path = Path("data/stream_sessions.csv"),
           model_path: Path = Path("models/risk_pipeline.joblib"),
           output_path: Path = Path("outputs/scored_sessions.csv"),
           errors_path: Path = Path("outputs/errors.jsonl"),
           quarantine_path: Path = Path("outputs/quarantine.jsonl"),
           summary_path: Path = Path("outputs/stream_summary.json"),
           rate: float = 0, queue_size: int = 256) -> dict:
    if not math.isfinite(rate) or rate < 0 or queue_size < 1:
        raise ValueError("rate must be finite/nonnegative; queue_size must be positive")
    paths = [input_path, model_path, output_path, errors_path, quarantine_path, summary_path]
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("All input/model/output paths must differ")
    pending = queue.Queue(maxsize=queue_size)
    cancel, ready = threading.Event(), threading.Event()
    counts = dict(received=0, scored=0, quarantined=0, failed=0, fallback_scored=0,
                  recovery_events=0, backpressure_waits=0, queue_high_water=0)
    failures: list[dict] = []

    def fatal(stage: str, exc: BaseException, context: dict | None = None) -> None:
        event = dict(event="fatal", stage=stage, error_type=type(exc).__name__, message=str(exc), **(context or {}))
        failures.append(event)
        LOGGER.error(json.dumps(event, sort_keys=True))
        cancel.set()

    def put(item) -> bool:
        while not cancel.is_set():
            try:
                pending.put(item, timeout=.05)
                counts["queue_high_water"] = max(counts["queue_high_water"], pending.qsize())
                return True
            except queue.Full:
                counts["backpressure_waits"] += 1
        return False

    def worker() -> None:
        stage = "worker_startup"
        context = {}
        try:
            # Load exactly once; producer waits for readiness before reading rows.
            model = joblib.load(model_path)
            if list(model.classes_) != [0, 1]:
                raise ValueError("Expected binary model classes [0,1]")
            metadata = model.training_metadata_["configuration"]
            if metadata["feature_version"] != FEATURE_VERSION:
                raise ValueError("Incompatible feature version")
            if metadata["versions"]["sklearn"] != sklearn.__version__:
                raise ValueError("Artifact sklearn version differs from runtime")
            with ExitStack() as stack:
                sinks = []
                for path in (output_path, errors_path, quarantine_path):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    sinks.append(stack.enter_context(path.open("w", encoding="utf-8", newline="")))
                scores_file, errors_file, quarantine_file = sinks
                writer = csv.DictWriter(scores_file, fieldnames=["record_index", "session_id", "risk_score", "processing_status"])
                writer.writeheader()
                scores_file.flush()
                ready.set()
                stage = "worker_processing"
                while not cancel.is_set():
                    try:
                        item = pending.get(timeout=.05)
                    except queue.Empty:
                        continue
                    if item is END:
                        break
                    index, record, width_error = item
                    session_id = record.get("session_id", "").strip()
                    context = dict(record_index=index, session_id=session_id or None)
                    if width_error or not session_id:
                        event = dict(event="quarantine", **context,
                                     reason="csv_width" if width_error else "missing_session_id",
                                     action="quarantined")
                        write_json(quarantine_file, event)
                        counts["quarantined"] += 1
                        continue
                    score, events = score_record(model, record)
                    for event in events:
                        write_json(errors_file, dict(event, **context, action="fallback_scored"))
                    writer.writerow(dict(**context, risk_score=score,
                                         processing_status="fallback" if events else "ok"))
                    scores_file.flush()
                    counts["scored"] += 1
                    counts["fallback_scored"] += bool(events)
                    counts["recovery_events"] += len(events)
                stage = "writer_close"
        except BaseException as exc:
            fatal(stage, exc, context)
        finally:
            ready.set()  # also releases startup wait on failure

    started = time.monotonic()
    consumer = threading.Thread(target=worker, name="inference-worker")
    consumer.start()
    eof = False
    try:
        while not ready.wait(.05):
            pass
        if not cancel.is_set():
            with input_path.open(encoding="utf-8", newline="") as source:
                reader = csv.reader(source, strict=True)
                header = next(reader)
                if len(header) != len(set(header)) or not REQUIRED <= set(header):
                    raise ValueError("Invalid stream header: duplicate or missing required columns")
                for index, fields in enumerate(reader):
                    if cancel.is_set():
                        break
                    counts["received"] += 1
                    record = dict(zip(header, (fields + [""] * len(header))[:len(header)]))
                    if not put((index, record, len(fields) != len(header))):
                        break
                    if rate and cancel.wait(1 / rate):
                        break
                else:
                    eof = True
            if eof:
                put(END)
        while consumer.is_alive():
            consumer.join(.05)
    except BaseException as exc:
        fatal("producer", exc)
    finally:
        cancel.set()
        consumer.join()
    completed = counts["scored"] + counts["quarantined"]
    counts["failed"] = counts["received"] - completed
    summary = dict(event="stream_summary", **counts, complete=eof and not failures,
                   fatal_errors=failures, elapsed_seconds=time.monotonic() - started,
                   queue_size=queue_size, rate=rate,
                   failed_index_range=[completed, counts["received"]] if counts["failed"] else None,
                   unread_input="none" if eof else "not consumed; count unknown")
    try:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except OSError as exc:
        fatal("summary_writer", exc)
        summary["complete"] = False
    LOGGER.info(json.dumps(summary, sort_keys=True))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("input", "data/stream_sessions.csv"), ("model", "models/risk_pipeline.joblib"),
                          ("output", "outputs/scored_sessions.csv"), ("errors", "outputs/errors.jsonl"),
                          ("quarantine", "outputs/quarantine.jsonl"), ("summary", "outputs/stream_summary.json")):
        parser.add_argument("--" + name, type=Path, default=Path(default))
    parser.add_argument("--rate", type=float, default=0, help="Maximum replay records/sec; 0 = no intentional pacing")
    parser.add_argument("--queue-size", type=int, default=256)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        result = replay(args.input, args.model, args.output, args.errors, args.quarantine, args.summary,
                        args.rate, args.queue_size)
    except (ValueError, OSError) as exc:
        LOGGER.error(json.dumps(dict(event="startup_error", message=str(exc))))
        raise SystemExit(1) from exc
    print(json.dumps(result, sort_keys=True))
    raise SystemExit(0 if result["complete"] else 1)


if __name__ == "__main__":
    main()
