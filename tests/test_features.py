"""Synthetic cases establish behavior independently of the held-out stream."""

import copy
import io
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from src.features import (
    CATEGORICAL_FEATURES, FEATURE_NAMES, NUMERIC_FEATURES, NUMERIC_INPUTS,
    RawSessionFeatureTransformer, build_preprocessor,
)


def record(**overrides):
    row = dict.fromkeys(NUMERIC_INPUTS, "1")
    row.update(
        event_ts="2026-09-05T06:00:00Z",
        sensor_payload=json.dumps({"gyro": {"mean": -2, "var": 4, "n": 10},
                                   "accel": {"mean": 4, "var": 2, "n": 20}}),
        granted_permissions="Camera; loc.fine; CAMERA; ;contacts",
        client_ua="GCApp/3.1.0 (os_a; build=stable)",
        connection_type=" WIFI ", os_family="OS_A", app_build_channel="stable",
    )
    row.update(overrides)
    return row


def extract(row):
    return RawSessionFeatureTransformer().fit([row]).transform_with_diagnostics([row])


def test_valid_sensor_summaries_and_permission_normalization():
    frame, events = extract(record())
    row = frame.iloc[0]
    assert not events
    assert row.sensor_count == 2
    assert row.sensor_samples_total == 30
    assert row.sensor_variance_mean == 3
    assert row.sensor_variance_max == 4
    assert row.sensor_abs_mean == 3
    assert row.sensor_has_gyro == row.sensor_has_accel == 1
    assert row.sensor_has_baro == 0
    assert row.permission_count == 3
    assert row["permission_has_camera"] == row["permission_has_loc.fine"] == 1
    assert row.connection_type == "wifi"


@pytest.mark.parametrize("value", [None, "", float("nan"), pd.NA, pd.NaT])
def test_missing_values_have_stable_explicit_flags(value):
    frame, events = extract(record(sensor_payload=value, event_ts=value, client_ua=value,
                                   granted_permissions=value, battery_level=value))
    row = frame.iloc[0]
    assert row.sensor_missing == row.timestamp_missing == row.ua_missing == row.permissions_missing == 1
    assert row.battery_level_missing == 1 and row.battery_level_invalid == 0
    assert row.sensor_invalid == row.timestamp_invalid == row.ua_unknown == 0
    assert np.isnan(row.sensor_count) and np.isnan(row.utc_hour_sin)
    assert len(events) == 5


@pytest.mark.parametrize("value", ["{", "[]", "null", 3, [], {"gyro": None},
    '{"gyro":{"mean":NaN,"var":1,"n":1}}',
    '{"gyro":{"mean":0,"var":1,"n":true}}',
    '{"gyro":{"mean":0,"var":-1,"n":1}}',
    '{"gyro":{"mean":0,"var":1,"n":1.5}}',
    '{"gyro":{"mean":"0","var":1,"n":1}}',
    '{"gyro":{"mean":0,"var":1,"n":1},"gyro":{"mean":0,"var":1,"n":2}}',
    {"gyro": {"mean": 0, "var": 1e308, "n": 1}, "accel": {"mean": 0, "var": 1e308, "n": 1}},
    pytest.param("[" * 2000, id="deeply_nested"), pytest.param("x" * 100_001, id="oversized")])
def test_bad_sensor_payloads_fall_back_as_a_whole(value):
    frame, events = extract(record(sensor_payload=value))
    row = frame.iloc[0]
    assert row.sensor_invalid == 1 and row.sensor_missing == 0
    assert np.isnan(row.sensor_count)
    assert row.sensor_has_gyro == 0
    assert events == [dict(event="feature_fallback", record_index=0, field="sensor_payload", reason="invalid_payload")]


def test_unknown_sensors_extra_fields_and_empty_payload():
    frame, events = extract(record(sensor_payload={"new_sensor": {"mean": -1, "var": 2, "n": 3, "extra": 9}}))
    row = frame.iloc[0]
    assert row.sensor_count == row.sensor_unknown_count == row.sensor_schema_unexpected == 1
    assert row.sensor_samples_total == 3
    assert events[0]["reason"] == "unexpected_schema"
    frame, events = extract(record(sensor_payload="{}"))
    row = frame.iloc[0]
    assert row.sensor_empty == 1 and row.sensor_invalid == 0
    assert row.sensor_count == row.sensor_samples_total == 0
    assert np.isnan(row.sensor_variance_mean)
    assert events[0]["reason"] == "empty_payload"


def test_time_is_normalized_to_utc_and_ignores_supplied_hour():
    left, _ = extract(record(event_ts="2026-09-05T09:00:00+03:00", hour_of_day="23"))
    right, _ = extract(record(event_ts="2026-09-05T06:00:00Z", hour_of_day="0"))
    assert_frame_equal(left, right)
    assert left.iloc[0].utc_hour_sin == pytest.approx(1)
    assert left.iloc[0].utc_hour_cos == pytest.approx(0, abs=1e-12)
    assert left.iloc[0].utc_weekend == 1
    assert left.iloc[0].utc_weekday_sin == pytest.approx(np.sin(2 * np.pi * 5 / 7))


@pytest.mark.parametrize("value", ["2026-02-30T00:00:00Z", "2026-09-01", "2026-09-01T00:00:00", {}, 12, "bad"])
def test_invalid_timestamps_have_explicit_fallback(value):
    frame, events = extract(record(event_ts=value))
    assert frame.iloc[0].timestamp_invalid == 1
    assert np.isnan(frame.iloc[0].utc_weekend)
    assert events[0]["field"] == "event_ts"


@pytest.mark.parametrize("value", ["GCApp/3.1.0 (os_a; build=stable)",
                                   "OS_A GCApp v3.1.0 [stable]", "  gcapp-3.1.0-STABLE os_a  "])
def test_client_formats_share_coarse_version(value):
    frame, events = extract(record(client_ua=value))
    assert frame.iloc[0].ua_version_major == 3
    assert frame.iloc[0].ua_unknown == 0
    assert not events
    assert "ua_os" not in frame and "ua_version_minor" not in frame


@pytest.mark.parametrize("value", ["unknown-client", [], 123, {"version": 4}])
def test_unrecognized_client_formats(value):
    frame, events = extract(record(client_ua=value))
    assert frame.iloc[0].ua_unknown == 1
    assert np.isnan(frame.iloc[0].ua_version_major)
    assert events[0]["reason"] == "unknown_format"


def test_permissions_unknown_and_unexpected_types():
    frame, events = extract(record(granted_permissions="CAMERA; future.scope; camera"))
    assert frame.iloc[0].permission_count == 2
    assert frame.iloc[0].permission_unknown_count == 1
    assert events[0]["reason"] == "unknown_tokens"
    frame, events = extract(record(granted_permissions=["camera"]))
    assert frame.iloc[0].permissions_invalid == 1
    assert frame.iloc[0].permission_count == 0


@pytest.mark.parametrize("value", ["-", "N/A", "NaN", "inf", True, {}, [], pytest.param(10**400, id="oversized_integer"), "-1"])
def test_numeric_corruption_is_flagged_not_treated_as_zero(value):
    frame, events = extract(record(retry_count=value))
    assert np.isnan(frame.iloc[0].retry_count)
    assert frame.iloc[0].retry_count_invalid == 1
    assert frame.iloc[0].retry_count_missing == 0
    assert events[0]["reason"] == "invalid_numeric"


def test_numeric_ranges_and_integer_counts():
    frame, events = extract(record(retry_count="1.5", battery_level="1.1"))
    assert frame.iloc[0].retry_count_invalid == frame.iloc[0].battery_level_invalid == 1
    assert len(events) == 2


def test_fixed_schema_missing_columns_extras_order_and_input_not_mutated():
    transformer = RawSessionFeatureTransformer().fit([record()])
    raw = pd.DataFrame([record(label=1, account_id="secret", noise_a=99, hour_of_day=22)], index=[91])
    original = raw.copy(deep=True)
    full, _ = transformer.transform_with_diagnostics(raw)
    reordered, _ = transformer.transform_with_diagnostics(raw[raw.columns[::-1]])
    absent, events = transformer.transform_with_diagnostics({})
    assert_frame_equal(raw, original)
    assert_frame_equal(full, reordered)
    assert full.index.tolist() == [91]
    assert tuple(full.columns) == tuple(absent.columns) == FEATURE_NAMES
    assert tuple(transformer.get_feature_names_out()) == FEATURE_NAMES
    assert not {"label", "account_id", "noise_a", "hour_of_day"} & set(full.columns)
    assert events
    assert all(isinstance(absent.iloc[0][name], str) for name in CATEGORICAL_FEATURES)


def test_preprocessor_uses_train_median_and_cannot_refit_during_transform():
    train = [record(handshake_ms=str(value)) for value in (10, 20, 30)]
    pipeline = build_preprocessor().fit(train)
    columns = pipeline.named_steps["columns"]
    numeric = columns.named_transformers_["numeric"]
    original_statistics = numeric.named_steps["imputer"].statistics_.copy()
    original_means = numeric.named_steps["scaler"].mean_.copy()
    original_categories = copy.deepcopy(columns.named_transformers_["categorical"].categories_)
    missing = pipeline.transform([record(handshake_ms="N/A", connection_type="satellite")])
    index = list(pipeline.get_feature_names_out()).index("numeric__handshake_ms")
    assert original_statistics[NUMERIC_FEATURES.index("handshake_ms")] == 20
    assert missing[0, index] == pytest.approx(0)  # median equals the training mean
    pipeline.transform([record(handshake_ms="100000", os_family="new_os")])
    np.testing.assert_array_equal(original_statistics, numeric.named_steps["imputer"].statistics_)
    np.testing.assert_array_equal(original_means, numeric.named_steps["scaler"].mean_)
    for before, after in zip(original_categories, columns.named_transformers_["categorical"].categories_):
        np.testing.assert_array_equal(before, after)
    assert np.isfinite(missing).all()


def test_unseen_categories_and_all_missing_training_columns_keep_schema():
    pipeline = build_preprocessor().fit([record(sensor_payload=None, event_ts=None, client_ua=None)])
    names = pipeline.get_feature_names_out().copy()
    output = pipeline.transform([record(connection_type="new", os_family="new", app_build_channel="new")])
    assert output.shape == (1, len(names))
    assert np.isfinite(output).all()
    assert "numeric__sensor_variance_mean" in names
    categorical_indices = [i for i, name in enumerate(names) if name.startswith("categorical__")]
    assert np.all(output[:, categorical_indices] == 0)
    np.testing.assert_array_equal(names, pipeline.get_feature_names_out())


def test_batch_single_record_and_serialized_pipeline_are_equivalent():
    pipeline = build_preprocessor().fit([record(handshake_ms="10"), record(handshake_ms="30")])
    rows = [record(), record(sensor_payload="{", event_ts=None, connection_type="new")]
    batch = pipeline.transform(rows)
    singles = np.vstack([pipeline.transform(row) for row in rows])
    np.testing.assert_allclose(batch, singles)
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer)
    buffer.seek(0)
    restored = joblib.load(buffer)
    np.testing.assert_allclose(batch, restored.transform(rows))
    np.testing.assert_array_equal(pipeline.get_feature_names_out(), restored.get_feature_names_out())
    assert isinstance(clone(pipeline), type(pipeline))


def test_structured_logs_have_reasons_without_raw_identifiers_or_payload(caplog):
    transformer = RawSessionFeatureTransformer().fit([record()])
    with caplog.at_level("WARNING", logger="src.features"):
        transformer.transform([record(sensor_payload="secret-truncated-payload", account_id="secret-account")])
    event = json.loads(caplog.records[0].message)
    assert event["reason"] == "invalid_payload"
    assert event["record_index"] == 0
    assert "secret" not in caplog.text


def test_not_fitted_and_ambiguous_container_errors_are_explicit():
    with pytest.raises(NotFittedError):
        build_preprocessor().transform([record()])
    with pytest.raises(NotFittedError):
        RawSessionFeatureTransformer().transform([record()])
    with pytest.raises(TypeError, match="Expected"):
        RawSessionFeatureTransformer().fit([[1, 2]])
    with pytest.raises(ValueError, match="Duplicate"):
        RawSessionFeatureTransformer().fit(pd.DataFrame([[1, 2]], columns=["a", "a"]))
