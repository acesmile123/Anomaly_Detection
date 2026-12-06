"""Read-only, deterministic CSV audit. No training or production feature code.

Run from the project root: python scripts/eda.py
Uses only Python 3.11+ standard libraries so source tokens are not lost to dtype
inference. The report explicitly distinguishes storage from inferred types.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics as stats
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

IDENTIFIERS = ("session_id", "account_id")
RAW = ("event_ts", "sensor_payload", "granted_permissions", "client_ua")
CATEGORICAL = ("connection_type", "os_family", "app_build_channel")
NUMERIC = (
    "handshake_ms", "retry_count", "sensor_consistency", "session_duration_s",
    "scan_duration_ms", "visible_network_count", "battery_level",
    "storage_free_ratio", "ram_used_ratio", "process_count", "step_ratio",
    "hour_of_day", "noise_a", "noise_b", "noise_c",
)
COUNTS = {"retry_count", "visible_network_count", "process_count", "hour_of_day"}
UNIT_INTERVAL = {"sensor_consistency", "battery_level", "storage_free_ratio", "ram_used_ratio"}
SENSORS = {"accel", "gyro", "grav", "rot", "prox", "baro", "mag", "light"}
UA_PATTERNS = (
    re.compile(r"GCApp/(?P<version>\d+\.\d+\.\d+) \((?P<os>os_[abc]); build=(?P<channel>stable|beta|internal)\)", re.I),
    re.compile(r"(?P<os>os_[abc]) GCApp v(?P<version>\d+\.\d+\.\d+) \[(?P<channel>stable|beta|internal)\]", re.I),
    re.compile(r"gcapp-(?P<version>\d+\.\d+\.\d+)-(?P<channel>stable|beta|internal) (?P<os>os_[abc])", re.I),
)


def number(value: str) -> tuple[float | None, str | None]:
    if not value.strip():
        return None, "missing"
    try:
        parsed = float(value)
    except ValueError:
        return None, "non_numeric"
    return (parsed, None) if math.isfinite(parsed) else (None, "non_finite")


def timestamp(value: str) -> tuple[datetime | None, str | None]:
    if not value.strip():
        return None, "missing"
    # Require a date and time, plus timezone; date-only/naive values are ambiguous.
    if not re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", value):
        return None, "invalid_timestamp"
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None, "invalid_timestamp"
    if parsed.tzinfo is None:
        return None, "timezone_missing"
    if parsed.utcoffset().total_seconds() != 0:
        return parsed.astimezone(timezone.utc), "non_utc_offset"
    return parsed.astimezone(timezone.utc), None


def payload(value: str) -> tuple[dict[str, Any] | None, str | None]:
    if not value.strip():
        return None, "missing"
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return None, "malformed_json"
    if not isinstance(parsed, dict):
        return None, "invalid_payload_shape"
    for sensor, reading in parsed.items():
        if sensor not in SENSORS or not isinstance(reading, dict):
            return None, "invalid_sensor_shape"
        if set(reading) != {"mean", "var", "n"}:
            return None, "invalid_sensor_fields"
        if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v)
               for v in reading.values()):
            return None, "invalid_sensor_number"
        if reading["var"] < 0 or reading["n"] < 0 or int(reading["n"]) != reading["n"]:
            return None, "invalid_sensor_range"
    return parsed, None


def ua(value: str) -> tuple[str | None, dict[str, str]]:
    for index, pattern in enumerate(UA_PATTERNS, 1):
        match = pattern.fullmatch(value.strip())
        if match:
            return f"format_{index}", {key: val.lower() for key, val in match.groupdict().items()}
    return None, {}


def summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return dict(n=0, min=None, p25=None, median=None, p75=None, max=None, mean=None, stdev=None)
    ordered = sorted(values)

    def quantile(fraction: float) -> float:
        position = (len(ordered) - 1) * fraction
        low = math.floor(position)
        high = math.ceil(position)
        return ordered[low] + (ordered[high] - ordered[low]) * (position - low)

    return dict(n=len(values), min=ordered[0], p25=quantile(.25), median=quantile(.5),
                p75=quantile(.75), max=ordered[-1], mean=stats.fmean(values), stdev=stats.pstdev(values))


def correlation(pairs: list[tuple[float, float]]) -> float | None:
    if len(pairs) < 2:
        return None
    xs, ys = zip(*pairs)
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    return stats.correlation(xs, ys)


def rank_auc(pairs: list[tuple[float, float]]) -> float | None:
    """Univariate rank diagnostic, with tied values receiving half credit."""
    groups: dict[float, Counter] = defaultdict(Counter)
    for value, label in pairs:
        groups[value][label] += 1
    positives = sum(group[1] for group in groups.values())
    negatives = sum(group[0] for group in groups.values())
    if not positives or not negatives:
        return None
    below = 0
    wins = 0.0
    for value in sorted(groups):
        group = groups[value]
        wins += group[1] * (below + group[0] / 2)
        below += group[0]
    return wins / (positives * negatives)


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]], list[dict[str, Any]]]:
    rows, events = [], []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader)
        if len(set(header)) != len(header):
            raise ValueError(f"Duplicate column names: {path}")
        for index, values in enumerate(reader):
            if len(values) != len(header):
                events.append(dict(record_index=index, field="<row>", reason="csv_width",
                                   value=f"expected {len(header)}, got {len(values)}"))
            rows.append(dict(zip(header, (values + [""] * len(header))[:len(header)])))
    return header, rows, events


def analyze(path: Path) -> tuple[dict[str, Any], list[dict[str, str]]]:
    header, rows, events = read_csv(path)
    expected = set(IDENTIFIERS + RAW + NUMERIC + CATEGORICAL)
    if "label" in header:
        expected.add("label")
    if set(header) != expected:
        raise ValueError(f"Unexpected schema in {path}: missing={expected-set(header)}, extra={set(header)-expected}")
    vectors: dict[str, list[float | None]] = {column: [] for column in NUMERIC}
    diagnostic_names = ("utc_hour", "utc_weekday", "sensor_count", "sensor_n_total",
                        "sensor_var_mean", "sensor_abs_mean", "permission_count", "ua_major",
                        "session_id_suffix")
    vectors.update({name: [] for name in diagnostic_names})
    dates: list[datetime | None] = []
    offsets, sensor_names, sensor_sizes, sensor_fields = Counter(), Counter(), Counter(), Counter()
    permission_tokens, permission_sizes, ua_formats, versions = Counter(), Counter(), Counter(), Counter()
    permission_sets: set[tuple[str, ...]] = set()
    ua_by_account: dict[str, set[str]] = defaultdict(set)
    os_mismatches = channel_mismatches = duplicate_permissions = empty_permission_tokens = 0
    sensor_values: dict[str, list[float]] = defaultdict(list)

    def event(index: int, field: str, reason: str, value: str) -> None:
        events.append(dict(record_index=index, session_id=rows[index].get("session_id"),
                           field=field, reason=reason, value=value[:120]))

    for index, row in enumerate(rows):
        for column in IDENTIFIERS:
            if not row[column].strip():
                event(index, column, "missing_identifier", row[column])
        if "label" in header and row["label"] not in {"0", "1"}:
            event(index, "label", "invalid_label", row["label"])
        for column in NUMERIC:
            value, reason = number(row[column])
            vectors[column].append(value)
            if reason:
                event(index, column, reason, row[column])
            elif value is not None:
                if column in COUNTS and not value.is_integer():
                    event(index, column, "fractional_count", row[column])
                if ((column in UNIT_INTERVAL and not 0 <= value <= 1)
                    or (column == "hour_of_day" and not 0 <= value <= 23)
                    or (column not in {"noise_a", "noise_b", "noise_c"} and value < 0)):
                    event(index, column, "out_of_range", row[column])
        parsed, reason = timestamp(row["event_ts"])
        dates.append(parsed)
        if reason:
            event(index, "event_ts", reason, row["event_ts"])
        vectors["utc_hour"].append(parsed.hour if parsed else None)
        vectors["utc_weekday"].append(parsed.weekday() if parsed else None)
        hour = vectors["hour_of_day"][-1]
        if parsed is not None and hour is not None:
            offsets[f"{(hour - parsed.hour) % 24:g}"] += 1

        sensors, reason = payload(row["sensor_payload"])
        if reason:
            event(index, "sensor_payload", reason, row["sensor_payload"])
        values = list(sensors.values()) if sensors is not None else []
        vectors["sensor_count"].append(len(sensors) if sensors is not None else None)
        vectors["sensor_n_total"].append(sum(v["n"] for v in values) if sensors is not None else None)
        vectors["sensor_var_mean"].append(stats.fmean(v["var"] for v in values) if values else None)
        vectors["sensor_abs_mean"].append(stats.fmean(abs(v["mean"]) for v in values) if values else None)
        if sensors is not None:
            sensor_sizes[len(sensors)] += 1
            sensor_names.update(sensors.keys())
            for reading in values:
                sensor_fields[",".join(sorted(reading))] += 1
                for key, value in reading.items():
                    sensor_values[key].append(value)

        tokens = [token.strip().lower() for token in row["granted_permissions"].split(";") if token.strip()]
        unique_tokens = sorted(set(tokens))
        duplicate_permissions += len(tokens) != len(unique_tokens)
        empty_permission_tokens += bool(tokens) and any(not token.strip() for token in row["granted_permissions"].split(";"))
        permission_tokens.update(unique_tokens)
        permission_sizes[len(unique_tokens)] += 1
        permission_sets.add(tuple(unique_tokens))
        vectors["permission_count"].append(len(unique_tokens))

        format_name, client = ua(row["client_ua"])
        ua_formats[format_name or "unrecognized"] += 1
        if not client:
            event(index, "client_ua", "unrecognized_ua", row["client_ua"])
        versions[client.get("version", "<unknown>")] += 1
        ua_by_account[row["account_id"]].add(client.get("version", "<unknown>"))
        vectors["ua_major"].append(int(client["version"].split(".")[0]) if client else None)
        os_mismatches += bool(client) and client["os"] != row["os_family"].lower()
        channel_mismatches += bool(client) and client["channel"] != row["app_build_channel"].lower()
        suffix = re.search(r"(\d+)$", row["session_id"])
        vectors["session_id_suffix"].append(int(suffix[1]) if suffix else None)

    label_counts = Counter(row["label"] for row in rows) if "label" in header else Counter()
    accounts: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        accounts[row["account_id"]].append(index)
    account_table = []
    for account, indices in sorted(accounts.items()):
        positive = sum(rows[i].get("label") == "1" for i in indices)
        account_table.append(dict(account_id=account, rows=len(indices), positives=positive if label_counts else None,
                                  positive_rate=positive / len(indices) if label_counts else None))
    valid_dates = [date for date in dates if date is not None]
    inversions = sum(right < left for left, right in zip(valid_dates, valid_dates[1:]))
    associations = []
    if label_counts and set(label_counts) <= {"0", "1"}:
        for name, vector in vectors.items():
            pairs = [(value, float(row["label"])) for value, row in zip(vector, rows) if value is not None]
            groups: dict[str, list[tuple[float, float]]] = defaultdict(list)
            for value, row in zip(vector, rows):
                if value is not None:
                    groups[row["account_id"]].append((value, float(row["label"])))
            centered = []
            for group in groups.values():
                mx = stats.fmean(x for x, _ in group)
                my = stats.fmean(y for _, y in group)
                centered.extend((x - mx, y - my) for x, y in group)
            associations.append(dict(feature=name, n=len(pairs), pearson=correlation(pairs),
                                     within_account_pearson=correlation(centered), rank_auc=rank_auc(pairs),
                                     mean_0=summary([x for x, y in pairs if y == 0])["mean"],
                                     mean_1=summary([x for x, y in pairs if y == 1])["mean"]))
    redundant = []
    for i, name in enumerate(NUMERIC):
        for other in NUMERIC[i + 1:]:
            pairs = [(x, y) for x, y in zip(vectors[name], vectors[other]) if x is not None and y is not None]
            coefficient = correlation(pairs)
            if coefficient is not None and abs(coefficient) >= .75:
                redundant.append(dict(left=name, right=other, pearson=coefficient, n=len(pairs)))
    categories = {}
    for column in CATEGORICAL:
        groups = defaultdict(list)
        for row in rows:
            groups[row[column]].append(row)
        categories[column] = {name: dict(rows=len(group), positives=sum(r.get("label") == "1" for r in group) if label_counts else None,
                                         accounts=len({r["account_id"] for r in group})) for name, group in sorted(groups.items())}
    missing = {column: sum(not row[column].strip() for row in rows) for column in header}
    inferred = {}
    for column in header:
        if column in IDENTIFIERS:
            inferred[column] = "identifier/string"
        elif column in RAW:
            inferred[column] = "raw structured/string"
        elif column in CATEGORICAL:
            inferred[column] = "categorical/string"
        else:
            parsed = [number(row[column]) for row in rows]
            valid = [value for value, _ in parsed if value is not None]
            inferred[column] = ("integer-like" if valid and all(v.is_integer() for v in valid) else "float-like")
            if any(reason not in {None, "missing"} for _, reason in parsed):
                inferred[column] += " + invalid text"
    event_counts = Counter((event["field"], event["reason"]) for event in events)
    result = dict(
        path=path.as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), rows=len(rows), header=header,
        inferred_types=inferred, missing=missing,
        unique={column: len({row[column] for row in rows if row[column].strip()}) for column in header},
        duplicate_rows=len(rows) - len({tuple(row[column] for column in header) for row in rows}),
        duplicate_session_ids=len(rows) - len({row["session_id"] for row in rows}),
        duplicate_non_id_rows=len(rows) - len({tuple(row[c] for c in header if c not in IDENTIFIERS) for row in rows}),
        label_counts=label_counts, account_count=len(accounts), account_size=summary([len(v) for v in accounts.values()]),
        accounts=account_table, positive_accounts=sum(a["positives"] > 0 for a in account_table) if label_counts else None,
        mixed_accounts=sum(0 < a["positives"] < a["rows"] for a in account_table) if label_counts else None,
        pure_positive_accounts=sum(a["positives"] == a["rows"] for a in account_table) if label_counts else None,
        positive_rate_by_account=summary([a["positive_rate"] for a in account_table]) if label_counts else None,
        numeric={name: summary([v for v in values if v is not None]) for name, values in vectors.items()},
        categories=categories, events=events,
        event_counts=[dict(field=field, reason=reason, count=count) for (field, reason), count in sorted(event_counts.items())],
        affected_rows=len({event["record_index"] for event in events}),
        timestamps=dict(min=min(valid_dates).isoformat() if valid_dates else None,
                        max=max(valid_dates).isoformat() if valid_dates else None,
                        adjacent_valid_inversions=inversions, valid=len(valid_dates), hour_offsets=offsets,
                        matching_hour=offsets["0"], mismatching_hour=sum(offsets.values()) - offsets["0"]),
        sensors=dict(names=sensor_names, counts=sensor_sizes, fields=sensor_fields,
                     measurements={name: summary(values) for name, values in sorted(sensor_values.items())}),
        permissions=dict(tokens=permission_tokens, counts=permission_sizes, canonical_sets=len(permission_sets),
                         duplicate_token_rows=duplicate_permissions, empty_token_rows=empty_permission_tokens),
        client=dict(formats=ua_formats, versions=versions, os_mismatches=os_mismatches,
                    channel_mismatches=channel_mismatches, versions_per_account=summary([len(v) for v in ua_by_account.values()])),
        associations=associations, redundant_numeric_pairs=redundant,
    )
    return result, rows


def fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(headers: list[str], rows: list[list[Any]]) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
                     + ["| " + " | ".join(map(fmt, row)) + " |" for row in rows])


def report(train: dict, stream: dict, train_rows: list[dict], stream_rows: list[dict]) -> str:
    sections = ["# Exploratory data analysis and quality audit", """## Reproduction and interpretation

Run from the project root: `python scripts/eda.py` (Python 3.11+; standard library only).
Alternatively, after setup: `make audit`. Output: this report and `outputs/eda_audit.json`
(all anomaly row indices, per-account counts, full version frequencies, and numeric diagnostics).
Use `python -m unittest discover -s tests -v` for audit tests without dependencies.
The CSVs are read-only; SHA-256 fingerprints identify the audited bytes.
The report is deterministic and contains no wall-clock generation timestamp.

CSV storage has strings, not native dtypes. The schema table reports semantic and
observed numeric types, not Pandas-inferred dtypes; empty/whitespace cells are
counted as missing and nonnumeric/nonfinite tokens are reported separately.
No dataset cleaning, production feature implementation, splitting, or training occurs.
Diagnostic aggregates here are EDA measurements only. All statistics below are
confirmed on these files; recommendations and causal explanations are hypotheses.
Association diagnostics use the full labelled dataset, so a future holdout will
not be completely untouched by exploratory analysis. Fix the split before model
development and avoid iterative feature/threshold selection against test results.
"""]
    sections.append("## File integrity and basic shape\n\n" + table(
        ["File", "Rows", "Columns", "Accounts", "Full-row duplicates", "Duplicate session IDs", "Duplicates excluding IDs"],
        [[d["path"], d["rows"], len(d["header"]), d["account_count"], d["duplicate_rows"], d["duplicate_session_ids"], d["duplicate_non_id_rows"]] for d in (train, stream)]))
    sections.extend(f"- `{d['path']}` SHA-256: `{d['sha256']}`" for d in (train, stream))
    sections.append("Training label counts: " + json.dumps(train["label_counts"], sort_keys=True)
                    + f"; suspicious prevalence = {train['label_counts'].get('1', 0) / train['rows']:.4%}. Stream has no label column.")
    sections.append("## Schema, missingness and distinct values\n\nIdentifiers: session/account IDs. Raw structured fields: timestamp, sensor JSON, permission list and client string. Categorical fields: connection, OS and build channel. Remaining 15 inputs are numeric. Label is the binary target.\n\n" + table(
        ["Column", "Train inferred type", "Stream inferred type", "Missing train", "Missing stream", "Distinct train", "Distinct stream"],
        [[column, train["inferred_types"][column], stream["inferred_types"].get(column, "absent"), train["missing"][column], stream["missing"].get(column, "absent"), train["unique"][column], stream["unique"].get(column, "absent")] for column in train["header"]]))
    sections.append("## Data quality findings\n\nIndices below are zero-based logical data-row indices (header excluded). Error events may overlap on a row. Missing numeric cells are events for auditing, not automatically corrupt records. Range checks cover nonnegative durations/counts/step ratio, [0,1] consistency/battery/storage/RAM ratios, integer counts and hours 0–23. Sensor values require finite numeric mean/var/n, nonnegative variance and integral nonnegative n. Unknown sensor names/shapes, non-UTC/naive timestamps, unrecognized UA, absent IDs/invalid labels and CSV-width errors are checked too. These checks do not prove all possible semantic defects are absent.")
    for d in (train, stream):
        sections.append(f"### {d['path']}\n\n" + table(["Field", "Issue", "Events"], [[e["field"], e["reason"], e["count"]] for e in d["event_counts"]])
                        + f"\n\nRows with any audited missing/invalid event: {d['affected_rows']}. Unlisted checked issue types have zero events.")
        unusual = [e for e in d["events"] if e["reason"] != "missing" or e["field"] not in {"sensor_consistency", "battery_level"}]
        sections.append(table(["Index", "Session ID", "Field", "Issue", "Token (up to 120 characters)"],
                              [[e["record_index"], e.get("session_id", ""), e["field"], e["reason"], repr(e["value"])] for e in unusual]))
    sections.append("## Numeric distributions and potential train/stream shift\n\nFinite values only; quartiles use linear interpolation. Different marginal distributions are observations, not proof of temporal drift; these files contain different account populations.\n\n" + table(
        ["Feature", "Train min / Q1 / median / Q3 / max", "Stream min / Q1 / median / Q3 / max", "Train mean", "Stream mean"],
        [[name, " / ".join(fmt(train["numeric"][name][k]) for k in ("min", "p25", "median", "p75", "max")), " / ".join(fmt(stream["numeric"][name][k]) for k in ("min", "p25", "median", "p75", "max")), train["numeric"][name]["mean"], stream["numeric"][name]["mean"]] for name in NUMERIC]))
    sections.append("## Sensor payload structure\n\n" + table(
        ["File", "Sensor presence counts", "Sensors per payload", "Nested key shapes"],
        [[d["path"], json.dumps(d["sensors"]["names"], sort_keys=True), json.dumps(d["sensors"]["counts"], sort_keys=True), json.dumps(d["sensors"]["fields"], sort_keys=True)] for d in (train, stream)]))
    sections.append(table(["File", "Nested measurement", "Min", "Median", "Max"],
                          [[d["path"], name, values["min"], values["median"], values["max"]] for d in (train, stream) for name, values in d["sensors"]["measurements"].items()]))
    sections.append("JSON key order and sensor subsets vary; do not encode raw serialized JSON or assume all sensors report. Negative sensor means are valid signed measurements. Truncated payloads must not be partially parsed as if complete.")
    sections.append("## Permissions\n\nTokens are split on semicolons, trimmed, lowercased and deduplicated for audit counts. Presence counts are per row.\n\n" + table(
        ["File", "Token presence", "Unique permission count distribution", "Canonical sets", "Repeated-token rows", "Empty interior token rows"],
        [[d["path"], json.dumps(d["permissions"]["tokens"], sort_keys=True), json.dumps(d["permissions"]["counts"], sort_keys=True), d["permissions"]["canonical_sets"], d["permissions"]["duplicate_token_rows"], d["permissions"]["empty_token_rows"]] for d in (train, stream)]))
    sections.append("## Client string structure and redundancy\n\nObserved formats (case-insensitive full matches): `GCApp/V (os_x; build=channel)`, `OS_X GCApp vV [channel]`, `gcapp-V-CHANNEL os_x`; V has three numeric components.\n\n" + table(
        ["File", "Format counts", "Versions", "OS disagreements", "Channel disagreements", "Versions/account min / median / max"],
        [[d["path"], json.dumps(d["client"]["formats"], sort_keys=True), len(d["client"]["versions"]), d["client"]["os_mismatches"], d["client"]["channel_mismatches"], " / ".join(fmt(d["client"]["versions_per_account"][k]) for k in ("min", "median", "max"))] for d in (train, stream)]))
    train_versions, stream_versions = set(train["client"]["versions"]), set(stream["client"]["versions"])
    sections.append(f"Stream-only versions: {len(stream_versions - train_versions)}; stream rows with those versions: {sum(stream['client']['versions'][v] for v in stream_versions - train_versions)}. Version frequency details are in JSON. OS/channel derived from UA duplicate the explicit columns whenever agreement is complete; client version is additional information but can fingerprint accounts.")
    sections.append("## Timestamp consistency\n\n" + table(
        ["File", "Earliest UTC", "Latest UTC", "Valid timestamps", "Adjacent valid inversions", "Hour agrees", "Hour disagrees"],
        [[d["path"], d["timestamps"]["min"], d["timestamps"]["max"], d["timestamps"]["valid"], d["timestamps"]["adjacent_valid_inversions"], d["timestamps"]["matching_hour"], d["timestamps"]["mismatching_hour"]] for d in (train, stream)]))
    sections.append("Inversions compare consecutive valid timestamps after excluding missing ones. `hour_of_day` comparison uses UTC, not the execution host timezone.\n\n" + table(
        ["Hour offset mod 24", "Train rows", "Stream rows"],
        [[offset, train["timestamps"]["hour_offsets"].get(str(offset), 0), stream["timestamps"]["hour_offsets"].get(str(offset), 0)] for offset in range(24)]))
    sections.append("Offsets across many hours rule out one fixed timezone shift as the explanation. Which field reflects real event time, and whether the supplied hour was independently synthesized, cannot be established from these CSVs. Preserve the original for audit; do not silently overwrite or call it a trustworthy timestamp-derived feature.")
    overlap = sorted({r["account_id"] for r in train_rows} & {r["account_id"] for r in stream_rows})
    session_overlap = len({r["session_id"] for r in train_rows} & {r["session_id"] for r in stream_rows})
    sections.append("## Accounts, duplicates and leakage\n\n" + f"Account overlap: {len(overlap)}. Session ID overlap: {session_overlap}. Input schemas match after removing train label: {train['header'][:-1] == stream['header']}.\n\n" + table(
        ["File", "Account count", "Sessions/account min", "Median", "Max"],
        [[d["path"], d["account_count"], d["account_size"]["min"], d["account_size"]["median"], d["account_size"]["max"]] for d in (train, stream)]))
    sections.append(f"Training accounts with any positives: {train['positive_accounts']}; mixed-label accounts: {train['mixed_accounts']}; all-positive accounts: {train['pure_positive_accounts']}; all-negative accounts: {train['account_count'] - train['positive_accounts']}. Account positive-rate distribution: `{json.dumps(train['positive_rate_by_account'], sort_keys=True)}`.")
    sections.append("Highest observed account rates (descriptive; small group counts matter):\n\n" + table(
        ["Account", "Rows", "Positive rows", "Positive rate"],
        [[a["account_id"], a["rows"], a["positives"], a["positive_rate"]] for a in sorted(train["accounts"], key=lambda a: (-a["positive_rate"], a["account_id"]))[:10]]))
    concentrated = [account for account in train["accounts"] if account["positive_rate"] > .5]
    concentrated_positives = sum(account["positives"] for account in concentrated)
    sections.append(f"Accounts with positive rate above 50%: {len(concentrated)}, containing {concentrated_positives} of {train['label_counts'].get('1', 0)} positives ({concentrated_positives / train['label_counts'].get('1', 1):.2%}). A holdout needs enough positive-bearing accounts, not just enough rows. Do not choose a split seed based on favorable model results.")
    sections.append("Account-disjoint holdout is required by our evaluation policy: a random row split would reuse account profiles. Session/account IDs are excluded from model inputs; ID prefixes also identify the source file. Client version is constant within each observed account and can proxy accounts; this is confirmed structure, not proof that version causes the outcome. OS/channel are not unique account keys (their per-category account coverage is below). Train and stream date ranges overlap, so this is an unseen-account test, not necessarily a future-time test. Keep label out of serving inputs and fit imputers/scalers/encoders only after splitting. Stream label patterns/accuracy cannot be evaluated because labels are absent.")
    sections.append("## Univariate label associations (descriptive, no model fit)\n\nPearson with the binary label is point-biserial correlation. Within-account correlation subtracts each account's feature and label means (not a grouped validation metric). Rank AUC is the exact empirical probability a positive row has a larger value than a negative, with half-credit for ties; a low value indicates inverse association. It is an in-sample diagnostic, **not model performance**. Missing feature values are excluded separately for each feature. Session suffix is included solely as a leakage diagnostic and must not be used as a feature.\n\n" + table(
        ["Feature", "Valid rows", "Mean label=0", "Mean label=1", "Pearson", "Within-account Pearson", "Rank AUC"],
        [[a[k] for k in ("feature", "n", "mean_0", "mean_1", "pearson", "within_account_pearson", "rank_auc")] for a in train["associations"]]))
    sections.append("## Categorical patterns\n\n" + table(
        ["Field", "Value", "Train rows", "Train positives", "Train positive rate", "Train accounts", "Stream rows"],
        [[column, name, info["rows"], info["positives"], info["positives"] / info["rows"], info["accounts"], stream["categories"][column].get(name, {}).get("rows", 0)] for column in CATEGORICAL for name, info in train["categories"][column].items()]))
    sections.append("## Numeric redundancy\n\nPairs with absolute Pearson correlation at least 0.75 (finite paired rows):\n\n" + table(
        ["File", "Left", "Right", "Pearson", "Paired rows"],
        [[d["path"], a["left"], a["right"], a["pearson"], a["n"]] for d in (train, stream) for a in d["redundant_numeric_pairs"]]))
    sections.append("If the table is empty, no original numeric pair met this screening threshold; nonlinear relationships and structured-field redundancy may still exist. Strong label associations do not alone prove leakage: feature availability and generation timing are unknown. No field can be certified pre-outcome solely from these synthetic files.")
    sections.append("## Interpretation of the observed associations\n\n" + table(
        ["Diagnostic", "Observed train Pearson", "Within-account Pearson", "Implication (hypothesis)"],
        [[name, next(a["pearson"] for a in train["associations"] if a["feature"] == name),
          next(a["within_account_pearson"] for a in train["associations"] if a["feature"] == name), implication]
         for name, implication in [
             ("handshake_ms", "Strong association; availability before scoring needs provenance confirmation."),
             ("sensor_consistency", "Strong inverse association; retain with missingness handling, verify generation timing."),
             ("sensor_var_mean", "Sensor JSON adds measurable marginal signal; summary features are justified."),
             ("permission_count", "Permission-set size is associated with label; preserve without raw-list encoding."),
             ("step_ratio", "Large attenuation after account centering suggests account confounding."),
             ("ua_major", "Constant within accounts; grouped evaluation is essential even for coarse version."),
             ("noise_a", "Marginal association largely disappears after centering; likely account-linked distraction."),
             ("noise_b", "Weak linear association; no evidence of a useful marginal signal."),
             ("noise_c", "Weak linear association; no evidence of a useful marginal signal."),
         ]]))
    sections.append(f"`noise_a` mean changes from {train['numeric']['noise_a']['mean']:.6g} in train to {stream['numeric']['noise_a']['mean']:.6g} in stream. Together with within-account attenuation, this supports conservative exclusion of this field; the generating mechanism remains unknown. Neither exact raw `client_ua` nor serialized sensor JSON is an appropriate categorical feature merely because it has many distinct values.")
    sections.append("""## Feature strategy and limitations

These are recommendations for the next milestone, not implemented behavior:

- Parse `event_ts` as timezone-aware UTC; derive cyclic hour and weekday/weekend,
  with an explicit missing/invalid indicator. Do not use epoch time or row order by
  default. Exclude the inconsistent supplied `hour_of_day` from the first baseline
  pending provenance clarification; its association is reported, not taken as proof
  of causality. Do not repair a missing timestamp from this hour.
- Summarize valid sensor objects using sensor count/presence, sample-count total,
  variance aggregates and absolute sensor-mean aggregates. Observed subsets and
  nested key schema motivate these features. On invalid JSON use missing summaries
  plus a parse-error indicator, log the recovery, and do not partially trust the payload.
- Encode permission-set size and observed token-presence flags. Deduplicate tokens
  to avoid depending on order/repetition. Do not one-hot the entire raw list.
- Parse the three observed client formats case-insensitively; retain a coarse major
  version and unknown-format flag initially. OS/channel already have explicit
  categorical fields; avoid duplicating them. Exact versions are account-linked and
  stream has unseen versions: avoid high-cardinality exact-string/version encoding.
- Convert numeric tokens with explicit validation, median-impute on training only,
  and add missing/error indicators for known missing/invalid fields. Do not treat
  `'-'` as zero. Keep ordinary counts, durations and ratios, then scale for logistic
  regression. Negative signed sensor means/noise values are not automatically errors.
- One-hot the three categorical columns with unknown-category handling. Treat the
  literal connection value `unknown` as a real category, not an empty cell.
- Treat `noise_a/b/c` as candidate distractors; inspect their association table.
  Weak marginal correlation is evidence for a conservative initial exclusion, not
  proof of independence or uselessness. Avoid a feature-search exercise here.
- Review the strongest association rows and metadata provenance before training.
  Account centering can expose account confounding but cannot prove leakage absent.
  Preserve an account-grouped evaluation and report class counts; do not claim
  high generalization from these full-data exploratory diagnostics.

Limitations: no hidden stream labels, no causal provenance, no model evaluation,
no statistical-significance/multiple-testing claims, no benchmark and no plots.
The script reads these small files into memory for EDA; this is intentionally
separate from the future streaming implementation. Strict CSV syntax errors abort
with a visible error; row-width defects are counted. Range constraints are stated
audit assumptions, not invented assignment requirements. Python 3.11 remains the
project target; validation on other interpreter versions does not certify it.
""")
    return "\n\n".join(sections) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/sessions_train.csv"))
    parser.add_argument("--stream", type=Path, default=Path("data/stream_sessions.csv"))
    parser.add_argument("--report", type=Path, default=Path("docs/EDA_REPORT.md"))
    parser.add_argument("--json", type=Path, default=Path("outputs/eda_audit.json"))
    args = parser.parse_args()
    inputs = {args.train.resolve(), args.stream.resolve()}
    destinations = [args.report.resolve(), args.json.resolve()]
    if any(path in inputs for path in destinations) or len(set(destinations)) != 2:
        parser.error("Report/JSON destinations must differ from inputs and from each other")
    fingerprints = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}
    train, train_rows = analyze(args.train)
    stream, stream_rows = analyze(args.stream)
    text = report(train, stream, train_rows, stream_rows)
    for path, fingerprint in fingerprints.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != fingerprint:
            raise RuntimeError(f"Input changed during audit: {path.name}")
    for path in (args.report, args.json):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text, encoding="utf-8")
    args.json.write_text(json.dumps(dict(train=train, stream=stream), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(event="audit_complete", train_rows=train["rows"], stream_rows=stream["rows"],
                          report=args.report.as_posix(), details=args.json.as_posix()), sort_keys=True))


if __name__ == "__main__":
    main()
