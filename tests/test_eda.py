"""Audit correctness tests, runnable with unittest or pytest; no ML dependencies."""

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import timezone
from pathlib import Path

from scripts import eda


class ParserTests(unittest.TestCase):
    def test_numeric_tokens_keep_missing_invalid_and_nonfinite_distinct(self):
        self.assertEqual(eda.number("  "), (None, "missing"))
        self.assertEqual(eda.number("N/A"), (None, "non_numeric"))
        self.assertEqual(eda.number("-"), (None, "non_numeric"))
        for token in ("NaN", "Infinity", "-inf"):
            self.assertEqual(eda.number(token), (None, "non_finite"))
        self.assertEqual(eda.number("-2.5"), (-2.5, None))

    def test_timestamps_reject_ambiguous_or_invalid_inputs(self):
        for token, reason in [("", "missing"), ("2026-09-01", "invalid_timestamp"),
                              ("2026-02-30T12:00:00Z", "invalid_timestamp"),
                              ("2026-09-01T12:00:00", "timezone_missing")]:
            self.assertEqual(eda.timestamp(token), (None, reason))

    def test_timezone_conversion_does_not_depend_on_host(self):
        parsed, reason = eda.timestamp("2026-09-01T03:00:00+03:00")
        self.assertEqual(reason, "non_utc_offset")
        self.assertEqual(parsed.hour, 0)
        self.assertEqual(parsed.tzinfo, timezone.utc)
        self.assertIsNone(eda.timestamp("2026-09-01T00:00:00Z")[1])

    def test_payload_valid_signed_means_and_empty_object(self):
        parsed, reason = eda.payload('{"gyro":{"mean":-1,"var":0,"n":5}}')
        self.assertIsNone(reason)
        self.assertEqual(parsed["gyro"]["mean"], -1)
        self.assertEqual(eda.payload("{}"), ({}, None))

    def test_payload_malformed_and_semantic_errors(self):
        for token, reason in [('{"gyro":', "malformed_json"), ("[]", "invalid_payload_shape"),
                              ('{"other":{}}', "invalid_sensor_shape"),
                              ('{"gyro":{"mean":0}}', "invalid_sensor_fields"),
                              ('{"gyro":{"mean":true,"var":1,"n":5}}', "invalid_sensor_number"),
                              ('{"gyro":{"mean":NaN,"var":1,"n":5}}', "invalid_sensor_number"),
                              ('{"gyro":{"mean":0,"var":-1,"n":5}}', "invalid_sensor_range"),
                              ('{"gyro":{"mean":0,"var":1,"n":1.5}}', "invalid_sensor_range")]:
            with self.subTest(token=token):
                self.assertEqual(eda.payload(token), (None, reason))

    def test_all_three_client_formats_normalize_the_same_information(self):
        for index, token in enumerate(["GCApp/3.1.0 (os_a; build=stable)",
                                       "OS_A GCApp v3.1.0 [stable]", "gcapp-3.1.0-STABLE os_a"], 1):
            name, parsed = eda.ua(token)
            self.assertEqual(name, f"format_{index}")
            self.assertEqual(parsed, dict(version="3.1.0", os="os_a", channel="stable"))
        self.assertEqual(eda.ua("unknown-client"), (None, {}))


class StatisticsTests(unittest.TestCase):
    def test_rank_auc_matches_pairwise_probability_including_ties(self):
        pairs = [(1, 0), (2, 1), (2, 0), (3, 1), (3, 0)]
        positives = [x for x, y in pairs if y == 1]
        negatives = [x for x, y in pairs if y == 0]
        expected = sum((p > n) + .5 * (p == n) for p in positives for n in negatives)
        self.assertAlmostEqual(eda.rank_auc(pairs), expected / (len(positives) * len(negatives)))
        self.assertIsNone(eda.rank_auc([(1, 0)]))

    def test_quantiles_and_undefined_correlation(self):
        self.assertEqual(eda.summary([1, 2, 3, 4])["p25"], 1.75)
        self.assertIsNone(eda.summary([])["median"])
        self.assertIsNone(eda.correlation([(1, 0), (1, 1)]))
        self.assertAlmostEqual(eda.correlation([(1, 1), (2, 2)]), 1)


def fixture_row(index: int, label: str | None = None) -> dict:
    row = {name: "1" for name in eda.NUMERIC}
    row.update(session_id=f"s_{index}", account_id=f"a_{index // 2}",
               event_ts=f"2026-09-01T0{index}:00:00Z", hour_of_day=str(index),
               sensor_payload='{"gyro":{"mean":-1,"var":1,"n":5}}',
               granted_permissions="camera;camera;loc.fine", client_ua="GCApp/3.1.0 (os_a; build=stable)",
               os_family="os_a", connection_type="wifi", app_build_channel="stable")
    if label is not None:
        row["label"] = label
    return row


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class AuditIntegrationTests(unittest.TestCase):
    def test_fixture_counts_hours_and_overlapping_bad_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            rows = [fixture_row(i, str(i % 2)) for i in range(4)]
            rows[2].update(hour_of_day="9", handshake_ms="N/A", retry_count="-", sensor_payload="{")
            rows[3]["event_ts"] = ""
            write_csv(path, rows)
            audit, _ = eda.analyze(path)
            self.assertEqual(audit["rows"], 4)
            self.assertEqual(audit["account_count"], 2)
            self.assertEqual(audit["mixed_accounts"], 2)
            self.assertEqual(audit["timestamps"]["matching_hour"], 2)
            self.assertEqual(audit["timestamps"]["mismatching_hour"], 1)
            self.assertEqual(audit["timestamps"]["hour_offsets"]["7"], 1)
            self.assertEqual(audit["affected_rows"], 2)
            self.assertEqual(len(audit["events"]), 4)
            self.assertEqual(audit["permissions"]["duplicate_token_rows"], 4)
            self.assertEqual(audit["numeric"]["permission_count"]["mean"], 2)

    def test_row_width_and_duplicate_header_are_visible(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "small.csv"
            path.write_text("a,b\n1\n1,2,3\n", encoding="utf-8")
            _, _, events = eda.read_csv(path)
            self.assertEqual([e["record_index"] for e in events], [0, 1])
            path.write_text("a,a\n1,2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                eda.read_csv(path)

    def test_cli_determinism_source_preservation_and_output_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, stream = root / "train.csv", root / "stream.csv"
            write_csv(train, [fixture_row(i, str(i % 2)) for i in range(4)])
            write_csv(stream, [fixture_row(i) for i in range(4)])
            before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (train, stream)}
            report, details = root / "report.md", root / "audit.json"
            command = [sys.executable, "scripts/eda.py", "--train", str(train), "--stream", str(stream),
                       "--report", str(report), "--json", str(details)]
            subprocess.run(command, check=True, capture_output=True, text=True)
            first = report.read_bytes(), details.read_bytes()
            subprocess.run(command, check=True, capture_output=True, text=True)
            self.assertEqual(first, (report.read_bytes(), details.read_bytes()))
            self.assertEqual(json.loads(details.read_text())["train"]["timestamps"]["matching_hour"], 4)
            result = subprocess.run(command[:-4] + ["--report", str(train), "--json", str(details)], capture_output=True)
            self.assertEqual(result.returncode, 2)
            for path, fingerprint in before.items():
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), fingerprint)


if __name__ == "__main__":
    unittest.main()
