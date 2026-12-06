import csv
import json
import subprocess
import sys
import time
import threading
from pathlib import Path

import joblib
import numpy as np
import pytest

from src import stream


def run_fixture(tmp_path, rows, **options):
    # Use a valid source row as fixture, without training/refitting anything.
    with Path("data/sessions_train.csv").open(newline="", encoding="utf-8") as f:
        base = next(csv.DictReader(f))
    base.pop("label")
    source = tmp_path / "input.csv"
    with source.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(base))
        writer.writeheader()
        for index, changes in enumerate(rows):
            writer.writerow(dict(base, session_id=f"test_{index}", **changes))
    return stream.replay(input_path=source, output_path=tmp_path / "scores.csv",
                         errors_path=tmp_path / "errors.jsonl", quarantine_path=tmp_path / "quarantine.jsonl",
                         summary_path=tmp_path / "summary.json", **options)


def test_order_recoveries_and_accounting(tmp_path):
    result = run_fixture(tmp_path, [{}, {"sensor_payload": "{"}, {"event_ts": ""},
                                    {"retry_count": "-", "handshake_ms": "N/A"}])
    assert result["complete"]
    assert result["received"] == result["scored"] == 4
    assert result["quarantined"] == result["failed"] == 0
    assert result["fallback_scored"] == 3
    with (tmp_path / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [row["session_id"] for row in rows] == [f"test_{i}" for i in range(4)]
    assert all(0 <= float(row["risk_score"]) <= 1 for row in rows)
    events = [json.loads(line) for line in (tmp_path / "errors.jsonl").read_text().splitlines()]
    assert {event["record_index"] for event in events} == {1, 2, 3}


def test_missing_id_quarantines_without_stopping(tmp_path):
    # Construct separately because dictionary kwargs must not duplicate session_id.
    result = run_fixture(tmp_path, [{}, {}])
    source = tmp_path / "input.csv"
    source.write_text(source.read_text().replace("test_0", ""))
    result = stream.replay(source, output_path=tmp_path / "scores.csv", errors_path=tmp_path / "errors.jsonl",
                           quarantine_path=tmp_path / "quarantine.jsonl", summary_path=tmp_path / "summary.json")
    assert result["complete"] and result["quarantined"] == result["scored"] == 1


def test_bounded_backpressure_load_once_and_pacing(tmp_path, monkeypatch):
    original_load, original_score = stream.joblib.load, stream.score_record
    loads = []
    def load(path):
        loads.append(path)
        return original_load(path)
    def slow(model, record):
        time.sleep(.12)
        return original_score(model, record)
    monkeypatch.setattr(stream.joblib, "load", load)
    monkeypatch.setattr(stream, "score_record", slow)
    result = run_fixture(tmp_path, [{}] * 5, queue_size=1)
    assert result["complete"] and result["scored"] == 5
    assert result["backpressure_waits"] > 0
    assert result["queue_high_water"] <= 1 and len(loads) == 1
    result = run_fixture(tmp_path, [{}] * 2, rate=5)
    assert result["elapsed_seconds"] >= .4


def test_model_failure_before_consumption(tmp_path):
    result = run_fixture(tmp_path, [{}], model_path=tmp_path / "absent.joblib")
    assert not result["complete"] and result["received"] == 0
    assert result["fatal_errors"][0]["stage"] == "worker_startup"


def test_writer_failure_cancels_full_queue(tmp_path, monkeypatch):
    original = stream.csv.DictWriter.writerow
    def broken(self, row):
        if "risk_score" in row and row["risk_score"] != "risk_score":
            raise OSError("simulated disk full")
        return original(self, row)
    monkeypatch.setattr(stream.csv.DictWriter, "writerow", broken)
    result = run_fixture(tmp_path, [{}] * 20, queue_size=1)
    assert not result["complete"]
    assert result["received"] == result["scored"] + result["quarantined"] + result["failed"]
    assert result["failed"] > 0 and result["failed_index_range"] is not None
    assert result["elapsed_seconds"] < 10


def test_score_path_matches_saved_pipeline():
    model = joblib.load("models/risk_pipeline.joblib")
    with Path("data/sessions_train.csv").open(newline="", encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    score, _ = stream.score_record(model, row)
    np.testing.assert_allclose(score, model.predict_proba(row)[0, 1])


def test_invalid_prediction_is_fatal_and_cli_exit_is_nonzero(tmp_path, monkeypatch):
    def invalid(*args):
        raise ValueError("Model produced an invalid risk score")
    monkeypatch.setattr(stream, "score_record", invalid)
    result = run_fixture(tmp_path, [{}] * 3, queue_size=1)
    assert not result["complete"] and result["failed"] >= 1
    process = subprocess.run([sys.executable, "-m", "src.stream", "--model", str(tmp_path / "absent"),
                              "--summary", str(tmp_path / "cli_summary.json")], capture_output=True, timeout=20)
    assert process.returncode == 1


def test_bad_rate_and_path_alias_do_not_touch_input(tmp_path):
    with pytest.raises(ValueError):
        stream.replay(rate=-1)
    with pytest.raises(ValueError):
        stream.replay(queue_size=0)
    with pytest.raises(ValueError):
        stream.replay(input_path=tmp_path / "same", output_path=tmp_path / "same")


def test_row_width_quarantine_and_output_startup_failure(tmp_path):
    run_fixture(tmp_path, [{}])
    source = tmp_path / "input.csv"
    with source.open("a", encoding="utf-8") as f:
        f.write("too,few,fields\n")
    result = stream.replay(source, output_path=tmp_path / "scores.csv", errors_path=tmp_path / "errors.jsonl",
                           quarantine_path=tmp_path / "quarantine.jsonl", summary_path=tmp_path / "summary.json")
    assert result["complete"] and result["quarantined"] == 1 and result["scored"] == 1
    result = stream.replay(source, output_path=tmp_path, summary_path=tmp_path / "summary.json")
    assert not result["complete"] and result["received"] == 0


def test_corrupt_artifact_does_not_consume_records(tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"not-a-model")
    result = run_fixture(tmp_path, [{}], model_path=bad)
    assert not result["complete"] and result["received"] == 0


def test_unknown_categories_no_fit_and_clean_worker_shutdown(tmp_path, monkeypatch):
    from sklearn.pipeline import Pipeline
    def forbidden(*args, **kwargs):
        raise AssertionError("Inference must not fit or retrain")
    monkeypatch.setattr(Pipeline, "fit", forbidden)
    result = run_fixture(tmp_path, [{"connection_type": "satellite", "os_family": "new_os",
                                     "app_build_channel": "unseen", "sensor_payload": "{"}], queue_size=1)
    assert result["complete"] and result["scored"] == 1
    assert result["received"] == result["scored"] + result["quarantined"] + result["failed"]
    assert not any(thread.name == "inference-worker" for thread in threading.enumerate())


def test_summary_write_failure_is_incomplete(tmp_path):
    run_fixture(tmp_path, [{}])
    result = stream.replay(tmp_path / "input.csv", output_path=tmp_path / "scores.csv",
                           errors_path=tmp_path / "errors.jsonl", quarantine_path=tmp_path / "quarantine.jsonl",
                           summary_path=tmp_path)
    assert not result["complete"]
    assert result["fatal_errors"][-1]["stage"] == "summary_writer"
