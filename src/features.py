"""Shared deterministic features and train-fitted preprocessing; no classifier.

Call build_preprocessor().fit(train_split) once, then transform validation or
stream records. Unknown fields, identifiers, labels and source hour are ignored.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

LOGGER = logging.getLogger(__name__)
FEATURE_VERSION = "1"
NUMERIC_INPUTS = (
    "handshake_ms", "retry_count", "sensor_consistency", "session_duration_s",
    "scan_duration_ms", "visible_network_count", "battery_level",
    "storage_free_ratio", "ram_used_ratio", "process_count", "step_ratio",
)
CATEGORICAL_FEATURES = ("connection_type", "os_family", "app_build_channel")
SENSORS = ("accel", "baro", "grav", "gyro", "light", "mag", "prox", "rot")
PERMISSIONS = ("accounts", "camera", "contacts", "loc.coarse", "loc.fine",
               "net.state", "phone.state", "sms", "storage.read", "wifi.state")
SENSOR_SUMMARIES = ("sensor_count", "sensor_samples_total", "sensor_variance_mean",
                    "sensor_variance_max", "sensor_abs_mean")
TIME_FEATURES = ("utc_hour_sin", "utc_hour_cos", "utc_weekday_sin", "utc_weekday_cos", "utc_weekend")
NUMERIC_FEATURES = (
    *NUMERIC_INPUTS,
    *(f"{name}_{flag}" for name in NUMERIC_INPUTS for flag in ("missing", "invalid")),
    *SENSOR_SUMMARIES, *(f"sensor_has_{sensor}" for sensor in SENSORS),
    "sensor_missing", "sensor_invalid", "sensor_empty", "sensor_unknown_count", "sensor_schema_unexpected",
    *TIME_FEATURES, "timestamp_missing", "timestamp_invalid",
    "permission_count", *(f"permission_has_{token}" for token in PERMISSIONS),
    "permissions_missing", "permissions_invalid", "permission_unknown_count",
    "ua_version_major", "ua_missing", "ua_unknown",
)
FEATURE_NAMES = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
UA_PATTERNS = tuple(re.compile(pattern, re.I) for pattern in (
    r"GCApp/(?P<version>\d+\.\d+\.\d+) \((?P<os>os_[a-z0-9]+); build=(?P<channel>[a-z0-9_]+)\)",
    r"(?P<os>os_[a-z0-9]+) GCApp v(?P<version>\d+\.\d+\.\d+) \[(?P<channel>[a-z0-9_]+)\]",
    r"gcapp-(?P<version>\d+\.\d+\.\d+)-(?P<channel>[a-z0-9_]+) (?P<os>os_[a-z0-9]+)",
))


def _missing(value: Any) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, Real):
        try:
            return math.isnan(value)
        except OverflowError:
            return False
    return False


def _finite(value: Any) -> float | None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (str, Real)):
        return None
    try:
        converted = float(value)
    except (ValueError, OverflowError):
        return None
    return converted if math.isfinite(converted) else None


def _frame(records: Any) -> pd.DataFrame:
    if isinstance(records, pd.DataFrame):
        frame = records
    elif isinstance(records, Mapping):
        frame = pd.DataFrame([records], dtype=object)
    elif isinstance(records, list) and all(isinstance(row, Mapping) for row in records):
        frame = pd.DataFrame(records, dtype=object)
    else:
        raise TypeError("Expected a DataFrame, one record mapping, or a list of record mappings")
    if frame.columns.has_duplicates:
        raise ValueError("Duplicate input column names are ambiguous")
    return frame


def _issue(index: int, field: str, reason: str) -> dict[str, Any]:
    # No raw payload or account/session identifiers in logs.
    return {"event": "feature_fallback", "record_index": index, "field": field, "reason": reason}


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON keys")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"Nonstandard JSON number: {value}")


def _sensors(value: Any) -> tuple[dict[str, dict[str, float]] | None, bool]:
    """All-or-nothing validation; extra fields/unknown sensors remain observable."""
    if isinstance(value, str):
        if len(value) > 100_000:
            return None, False
        try:
            value = json.loads(value, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        except (ValueError, RecursionError):
            return None, False
    if not isinstance(value, dict):
        return None, False
    result = {}
    unexpected = False
    for name, reading in value.items():
        if not isinstance(name, str) or not isinstance(reading, dict) or not {"mean", "var", "n"} <= reading.keys():
            return None, False
        unexpected |= name not in SENSORS or set(reading) != {"mean", "var", "n"}
        if any(isinstance(reading[key], str) for key in ("mean", "var", "n")):
            return None, False
        numbers = {key: _finite(reading[key]) for key in ("mean", "var", "n")}
        if any(v is None for v in numbers.values()):
            return None, False
        if numbers["var"] < 0 or numbers["n"] < 0 or not numbers["n"].is_integer():
            return None, False
        result[name] = numbers
    # Prevent finite input values whose aggregate overflows from reaching sklearn.
    if result and not all(math.isfinite(sum(reading[key] for reading in result.values()))
                          for key in ("var", "n")):
        return None, False
    return result, unexpected


class RawSessionFeatureTransformer(TransformerMixin, BaseEstimator):
    """Stateless values; fit establishes the sklearn lifecycle, not statistics.

    transform_with_diagnostics returns (features, per-field recovery events).
    transform returns just features and emits the same events as JSON warnings.
    Diagnostics indices are zero-based positions within the supplied batch.
    """

    def fit(self, X: Any, y: Any = None) -> RawSessionFeatureTransformer:
        _frame(X)
        self.fitted_ = True
        return self

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, "fitted_")
        return np.asarray(FEATURE_NAMES, dtype=object)

    def transform(self, X: Any) -> pd.DataFrame:
        features, events = self.transform_with_diagnostics(X)
        for event in events:
            LOGGER.warning(json.dumps(event, sort_keys=True))
        return features

    def transform_with_diagnostics(self, X: Any) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
        check_is_fitted(self, "fitted_")
        frame = _frame(X)
        rows, events = [], []
        records = frame.to_dict(orient="records") if len(frame.columns) else [{} for _ in range(len(frame))]
        for position, record in enumerate(records):
            values, diagnostics = self._record(record, position)
            rows.append(values)
            events.extend(diagnostics)
        return pd.DataFrame(rows, columns=FEATURE_NAMES, index=frame.index), events

    @staticmethod
    def _record(record: Mapping, index: int) -> tuple[dict, list[dict]]:
        values: dict[str, Any] = dict.fromkeys(NUMERIC_FEATURES, 0.0)
        events = []
        for name in NUMERIC_INPUTS:
            raw = record.get(name)
            missing = _missing(raw)
            parsed = None if missing else _finite(raw)
            if parsed is not None and (parsed < 0
                or (name in {"sensor_consistency", "battery_level", "storage_free_ratio", "ram_used_ratio"} and parsed > 1)
                or (name in {"retry_count", "visible_network_count", "process_count"} and not parsed.is_integer())):
                parsed = None
            invalid = not missing and parsed is None
            values[name] = np.nan if parsed is None else parsed
            values[f"{name}_missing"] = float(missing)
            values[f"{name}_invalid"] = float(invalid)
            if missing or invalid:
                events.append(_issue(index, name, "missing" if missing else "invalid_numeric"))

        raw = record.get("sensor_payload")
        missing = _missing(raw)
        sensors, unexpected = (None, False) if missing else _sensors(raw)
        values["sensor_missing"] = float(missing)
        values["sensor_invalid"] = float(not missing and sensors is None)
        if sensors is None:
            values.update(dict.fromkeys(SENSOR_SUMMARIES, np.nan))
            events.append(_issue(index, "sensor_payload", "missing" if missing else "invalid_payload"))
        else:
            readings = list(sensors.values())
            values["sensor_count"] = float(len(sensors))
            values["sensor_empty"] = float(not sensors)
            values["sensor_samples_total"] = sum(r["n"] for r in readings)
            values["sensor_variance_mean"] = sum(r["var"] / len(readings) for r in readings) if readings else np.nan
            values["sensor_variance_max"] = max((r["var"] for r in readings), default=np.nan)
            values["sensor_abs_mean"] = sum(abs(r["mean"]) / len(readings) for r in readings) if readings else np.nan
            for name in SENSORS:
                values[f"sensor_has_{name}"] = float(name in sensors)
            values["sensor_unknown_count"] = float(len(set(sensors) - set(SENSORS)))
            values["sensor_schema_unexpected"] = float(unexpected)
            if unexpected or not sensors:
                events.append(_issue(index, "sensor_payload", "unexpected_schema" if unexpected else "empty_payload"))

        raw = record.get("event_ts")
        missing = _missing(raw)
        parsed_time = None
        if not missing:
            try:
                if isinstance(raw, str) and re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", raw.strip()):
                    parsed_time = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
                elif isinstance(raw, datetime):
                    parsed_time = raw
                if parsed_time is not None:
                    parsed_time = parsed_time.astimezone(timezone.utc) if parsed_time.tzinfo is not None else None
            except (ValueError, OverflowError):
                parsed_time = None
        values["timestamp_missing"] = float(missing)
        values["timestamp_invalid"] = float(not missing and parsed_time is None)
        if parsed_time is None:
            values.update(dict.fromkeys(TIME_FEATURES, np.nan))
            events.append(_issue(index, "event_ts", "missing" if missing else "invalid_timestamp"))
        else:
            hour_angle = 2 * math.pi * parsed_time.hour / 24
            day_angle = 2 * math.pi * parsed_time.weekday() / 7
            values.update(zip(TIME_FEATURES, (math.sin(hour_angle), math.cos(hour_angle),
                                            math.sin(day_angle), math.cos(day_angle), float(parsed_time.weekday() >= 5))))

        raw = record.get("granted_permissions")
        missing = _missing(raw)
        invalid = not missing and not isinstance(raw, str)
        tokens = set(token.strip().casefold() for token in raw.split(";") if token.strip()) if isinstance(raw, str) else set()
        values["permission_count"] = float(len(tokens))
        values["permissions_missing"] = float(missing)
        values["permissions_invalid"] = float(invalid)
        values["permission_unknown_count"] = float(len(tokens - set(PERMISSIONS)))
        for token in PERMISSIONS:
            values[f"permission_has_{token}"] = float(token in tokens)
        if missing or invalid or values["permission_unknown_count"]:
            events.append(_issue(index, "granted_permissions", "missing" if missing else "invalid_type" if invalid else "unknown_tokens"))

        raw = record.get("client_ua")
        missing = _missing(raw)
        match = next((match for pattern in UA_PATTERNS if (match := pattern.fullmatch(raw.strip()))), None) if isinstance(raw, str) else None
        major = _finite(match["version"].split(".")[0]) if match else None
        values["ua_version_major"] = major if major is not None else np.nan
        values["ua_missing"] = float(missing)
        values["ua_unknown"] = float(not missing and major is None)
        if missing or major is None:
            events.append(_issue(index, "client_ua", "missing" if missing else "unknown_format"))
        # OS/channel are already explicit fields; do not duplicate them from UA.
        for name in CATEGORICAL_FEATURES:
            raw = record.get(name)
            if isinstance(raw, str) and raw.strip():
                values[name] = raw.strip().casefold()
            else:
                values[name] = "__missing__"
                events.append(_issue(index, name, "missing" if _missing(raw) else "invalid_type"))
        return values, events


def build_preprocessor() -> Pipeline:
    """Unfitted pipeline. Fit only on the training split; never fit on stream.

    keep_empty_features retains entirely missing training columns with zero
    fallback. Explicit fixed indicators also cover errors first seen at inference.
    """
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ])
    columns = ColumnTransformer([
        ("numeric", numeric, list(NUMERIC_FEATURES)),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORICAL_FEATURES)),
    ], remainder="drop", verbose_feature_names_out=True)
    return Pipeline([("features", RawSessionFeatureTransformer()), ("columns", columns)])
