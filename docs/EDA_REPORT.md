# Exploratory data analysis and quality audit

## Reproduction and interpretation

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


## File integrity and basic shape

| File | Rows | Columns | Accounts | Full-row duplicates | Duplicate session IDs | Duplicates excluding IDs |
| --- | --- | --- | --- | --- | --- | --- |
| data/sessions_train.csv | 15368 | 25 | 140 | 0 | 0 | 0 |
| data/stream_sessions.csv | 4430 | 24 | 40 | 0 | 0 | 0 |

- `data/sessions_train.csv` SHA-256: `2cb1b464d706010b75d61e134142b4140bd9797a2f221c13231a9257a070d853`

- `data/stream_sessions.csv` SHA-256: `3174f7b50fad612fbb3a52da7bb48f5746154d9fd6e123631cda5b2e6f221483`

Training label counts: {"0": 14722, "1": 646}; suspicious prevalence = 4.2035%. Stream has no label column.

## Schema, missingness and distinct values

Identifiers: session/account IDs. Raw structured fields: timestamp, sensor JSON, permission list and client string. Categorical fields: connection, OS and build channel. Remaining 15 inputs are numeric. Label is the binary target.

| Column | Train inferred type | Stream inferred type | Missing train | Missing stream | Distinct train | Distinct stream |
| --- | --- | --- | --- | --- | --- | --- |
| session_id | identifier/string | identifier/string | 0 | 0 | 15368 | 4430 |
| account_id | identifier/string | identifier/string | 0 | 0 | 140 | 40 |
| event_ts | raw structured/string | raw structured/string | 0 | 2 | 15368 | 4428 |
| sensor_payload | raw structured/string | raw structured/string | 0 | 0 | 15368 | 4430 |
| granted_permissions | raw structured/string | raw structured/string | 0 | 0 | 1021 | 943 |
| client_ua | raw structured/string | raw structured/string | 0 | 0 | 2128 | 611 |
| handshake_ms | float-like | float-like + invalid text | 0 | 0 | 9305 | 3756 |
| retry_count | integer-like | integer-like + invalid text | 0 | 0 | 8 | 8 |
| sensor_consistency | float-like | float-like | 634 | 181 | 931 | 833 |
| session_duration_s | float-like | float-like | 0 | 0 | 13221 | 4238 |
| scan_duration_ms | float-like | float-like | 0 | 0 | 14016 | 4314 |
| visible_network_count | integer-like | integer-like | 0 | 0 | 21 | 20 |
| battery_level | float-like | float-like | 1005 | 327 | 986 | 906 |
| storage_free_ratio | float-like | float-like | 0 | 0 | 876 | 755 |
| ram_used_ratio | float-like | float-like | 0 | 0 | 852 | 767 |
| process_count | integer-like | integer-like | 0 | 0 | 202 | 185 |
| step_ratio | float-like | float-like | 0 | 0 | 359 | 286 |
| hour_of_day | integer-like | integer-like | 0 | 0 | 24 | 24 |
| connection_type | categorical/string | categorical/string | 0 | 0 | 4 | 4 |
| os_family | categorical/string | categorical/string | 0 | 0 | 3 | 3 |
| app_build_channel | categorical/string | categorical/string | 0 | 0 | 3 | 3 |
| noise_a | float-like | float-like | 0 | 0 | 6219 | 3061 |
| noise_b | float-like | float-like | 0 | 0 | 7842 | 3537 |
| noise_c | float-like | float-like | 0 | 0 | 7623 | 3549 |
| label | integer-like | absent | 0 | absent | 2 | absent |

## Data quality findings

Indices below are zero-based logical data-row indices (header excluded). Error events may overlap on a row. Missing numeric cells are events for auditing, not automatically corrupt records. Range checks cover nonnegative durations/counts/step ratio, [0,1] consistency/battery/storage/RAM ratios, integer counts and hours 0–23. Sensor values require finite numeric mean/var/n, nonnegative variance and integral nonnegative n. Unknown sensor names/shapes, non-UTC/naive timestamps, unrecognized UA, absent IDs/invalid labels and CSV-width errors are checked too. These checks do not prove all possible semantic defects are absent.

### data/sessions_train.csv

| Field | Issue | Events |
| --- | --- | --- |
| battery_level | missing | 1005 |
| sensor_consistency | missing | 634 |

Rows with any audited missing/invalid event: 1599. Unlisted checked issue types have zero events.

| Index | Session ID | Field | Issue | Token (up to 120 characters) |
| --- | --- | --- | --- | --- |

### data/stream_sessions.csv

| Field | Issue | Events |
| --- | --- | --- |
| battery_level | missing | 327 |
| event_ts | missing | 2 |
| handshake_ms | non_numeric | 2 |
| retry_count | non_numeric | 2 |
| sensor_consistency | missing | 181 |
| sensor_payload | malformed_json | 2 |

Rows with any audited missing/invalid event: 500. Unlisted checked issue types have zero events.

| Index | Session ID | Field | Issue | Token (up to 120 characters) |
| --- | --- | --- | --- | --- |
| 669 | h_001175 | event_ts | missing | '' |
| 1296 | h_003290 | sensor_payload | malformed_json | '{"baro":{"mean":-1.05,"var":1.275,"n":28},"rot":{"mean":1.68,"var":1.796,"n":58},"' |
| 1822 | h_002317 | handshake_ms | non_numeric | 'N/A' |
| 2017 | h_001300 | handshake_ms | non_numeric | 'N/A' |
| 2281 | h_000748 | sensor_payload | malformed_json | '{"accel":{"mean":0.72,"var":1.226,"n":13},"rot":{"mean":0.82,"var":0.833,"n":37},"prox":{"mean":-2.39,' |
| 2456 | h_000386 | retry_count | non_numeric | '-' |
| 2976 | h_003196 | retry_count | non_numeric | '-' |
| 3477 | h_004034 | event_ts | missing | '' |

## Numeric distributions and potential train/stream shift

Finite values only; quartiles use linear interpolation. Different marginal distributions are observations, not proof of temporal drift; these files contain different account populations.

| Feature | Train min / Q1 / median / Q3 / max | Stream min / Q1 / median / Q3 / max | Train mean | Stream mean |
| --- | --- | --- | --- | --- |
| handshake_ms | 5.08 / 38.52 / 60.12 / 94.125 / 916.46 | 7.74 / 38.93 / 59.595 / 98.7325 / 993.54 | 77.0401 | 85.9088 |
| retry_count | 0 / 0 / 1 / 2 / 7 | 0 / 0 / 1 / 2 / 6 | 1.288 | 1.24932 |
| sensor_consistency | 0 / 0.65 / 0.845 / 1 / 1 | 0 / 0.552 / 0.761 / 1 / 1 | 0.781198 | 0.723976 |
| session_duration_s | 18.59 / 139.78 / 222.75 / 361.767 / 3731.92 | 14.25 / 141.38 / 225.68 / 363.803 / 5147.69 | 287.422 | 289.214 |
| scan_duration_ms | 55.54 / 305.973 / 445.37 / 644.39 / 3207.79 | 44.45 / 303.835 / 443.175 / 637.447 / 4531.22 | 517.053 | 514.225 |
| visible_network_count | 0 / 5 / 7 / 10 / 20 | 0 / 5 / 7 / 10 / 19 | 7.47462 | 7.51196 |
| battery_level | 0.01 / 0.408 / 0.582 / 0.755 / 1 | 0.01 / 0.403 / 0.581 / 0.761 / 1 | 0.576351 | 0.579311 |
| storage_free_ratio | 0.01 / 0.306 / 0.424 / 0.53225 / 0.989 | 0.01 / 0.295 / 0.415 / 0.526 / 1 | 0.419634 | 0.411618 |
| ram_used_ratio | 0.021 / 0.508 / 0.621 / 0.735 / 1 | 0.02 / 0.50725 / 0.621 / 0.733 / 1 | 0.620828 | 0.618172 |
| process_count | 13 / 94 / 118 / 143 / 227 | 16 / 96 / 117 / 142 / 211 | 117.447 | 118.306 |
| step_ratio | 1e-05 / 0.00014 / 0.00027 / 0.00053 / 0.01193 | 1e-05 / 0.0001425 / 0.00027 / 0.00055 / 0.02001 | 0.000435169 | 0.000470196 |
| hour_of_day | 0 / 6 / 12 / 18 / 23 | 0 / 6 / 12 / 17 / 23 | 11.5849 | 11.5296 |
| noise_a | -5.226 / -1.04725 / 0.262 / 1.47725 / 6.26 | -4.908 / -1.614 / -0.591 / 0.62975 / 4.125 | 0.242805 | -0.405693 |
| noise_b | 0.01 / 24.865 / 49.98 / 74.8025 / 100 | 0 / 24.4475 / 49.88 / 75.1425 / 100 | 49.8286 | 49.9628 |
| noise_c | -11.455 / -1.635 / 0.039 / 1.677 / 9.59 | -8.797 / -1.69025 / -0.039 / 1.71825 / 7.673 | 0.0196991 | -0.0199404 |

## Sensor payload structure

| File | Sensor presence counts | Sensors per payload | Nested key shapes |
| --- | --- | --- | --- |
| data/sessions_train.csv | {"accel": 9557, "baro": 9535, "grav": 9489, "gyro": 9584, "light": 9581, "mag": 9562, "prox": 9576, "rot": 9548} | {"1": 30, "2": 299, "3": 1343, "4": 3648, "5": 4950, "6": 3511, "7": 1329, "8": 258} | {"mean,n,var": 76432} |
| data/stream_sessions.csv | {"accel": 2710, "baro": 2760, "grav": 2733, "gyro": 2792, "light": 2719, "mag": 2740, "prox": 2753, "rot": 2795} | {"1": 3, "2": 79, "3": 416, "4": 1028, "5": 1455, "6": 996, "7": 378, "8": 73} | {"mean,n,var": 22002} |

| File | Nested measurement | Min | Median | Max |
| --- | --- | --- | --- | --- |
| data/sessions_train.csv | mean | -4.16 | -0.01 | 3.89 |
| data/sessions_train.csv | n | 5 | 32 | 59 |
| data/sessions_train.csv | var | 0 | 0.994 | 2.886 |
| data/stream_sessions.csv | mean | -3.91 | 0.01 | 3.61 |
| data/stream_sessions.csv | n | 5 | 32 | 59 |
| data/stream_sessions.csv | var | 0 | 0.986 | 2.489 |

JSON key order and sensor subsets vary; do not encode raw serialized JSON or assume all sensors report. Negative sensor means are valid signed measurements. Truncated payloads must not be partially parsed as if complete.

## Permissions

Tokens are split on semicolons, trimmed, lowercased and deduplicated for audit counts. Presence counts are per row.

| File | Token presence | Unique permission count distribution | Canonical sets | Repeated-token rows | Empty interior token rows |
| --- | --- | --- | --- | --- | --- |
| data/sessions_train.csv | {"accounts": 6321, "camera": 6200, "contacts": 6267, "loc.coarse": 6210, "loc.fine": 6334, "net.state": 6245, "phone.state": 6221, "sms": 6235, "storage.read": 6133, "wifi.state": 6235} | {"1": 665, "2": 1719, "3": 3109, "4": 4004, "5": 3272, "6": 1814, "7": 601, "8": 155, "9": 26, "10": 3} | 1021 | 0 | 0 |
| data/stream_sessions.csv | {"accounts": 1793, "camera": 1774, "contacts": 1883, "loc.coarse": 1797, "loc.fine": 1781, "net.state": 1776, "phone.state": 1788, "sms": 1713, "storage.read": 1801, "wifi.state": 1830} | {"1": 205, "2": 472, "3": 919, "4": 1182, "5": 900, "6": 513, "7": 195, "8": 37, "9": 7} | 943 | 0 | 0 |

## Client string structure and redundancy

Observed formats (case-insensitive full matches): `GCApp/V (os_x; build=channel)`, `OS_X GCApp vV [channel]`, `gcapp-V-CHANNEL os_x`; V has three numeric components.

| File | Format counts | Versions | OS disagreements | Channel disagreements | Versions/account min / median / max |
| --- | --- | --- | --- | --- | --- |
| data/sessions_train.csv | {"format_1": 5090, "format_2": 5060, "format_3": 5218} | 120 | 0 | 0 | 1 / 1 / 1 |
| data/stream_sessions.csv | {"format_1": 1488, "format_2": 1468, "format_3": 1474} | 35 | 0 | 0 | 1 / 1 / 1 |

Stream-only versions: 30; stream rows with those versions: 3876. Version frequency details are in JSON. OS/channel derived from UA duplicate the explicit columns whenever agreement is complete; client version is additional information but can fingerprint accounts.

## Timestamp consistency

| File | Earliest UTC | Latest UTC | Valid timestamps | Adjacent valid inversions | Hour agrees | Hour disagrees |
| --- | --- | --- | --- | --- | --- | --- |
| data/sessions_train.csv | 2026-09-01T00:36:56.763799+00:00 | 2026-10-31T00:38:47.023142+00:00 | 15368 | 7678 | 616 | 14752 |
| data/stream_sessions.csv | 2026-09-01T01:01:53.087714+00:00 | 2026-10-30T23:43:58.604554+00:00 | 4428 | 0 | 207 | 4221 |

Inversions compare consecutive valid timestamps after excluding missing ones. `hour_of_day` comparison uses UTC, not the execution host timezone.

| Hour offset mod 24 | Train rows | Stream rows |
| --- | --- | --- |
| 0 | 616 | 207 |
| 1 | 619 | 163 |
| 2 | 665 | 184 |
| 3 | 625 | 179 |
| 4 | 646 | 224 |
| 5 | 616 | 181 |
| 6 | 604 | 208 |
| 7 | 657 | 191 |
| 8 | 625 | 196 |
| 9 | 682 | 180 |
| 10 | 633 | 182 |
| 11 | 668 | 170 |
| 12 | 600 | 166 |
| 13 | 666 | 182 |
| 14 | 681 | 182 |
| 15 | 606 | 188 |
| 16 | 678 | 168 |
| 17 | 679 | 177 |
| 18 | 640 | 168 |
| 19 | 637 | 181 |
| 20 | 644 | 193 |
| 21 | 635 | 192 |
| 22 | 599 | 188 |
| 23 | 647 | 178 |

Offsets across many hours rule out one fixed timezone shift as the explanation. Which field reflects real event time, and whether the supplied hour was independently synthesized, cannot be established from these CSVs. Preserve the original for audit; do not silently overwrite or call it a trustworthy timestamp-derived feature.

## Accounts, duplicates and leakage

Account overlap: 0. Session ID overlap: 0. Input schemas match after removing train label: True.

| File | Account count | Sessions/account min | Median | Max |
| --- | --- | --- | --- | --- |
| data/sessions_train.csv | 140 | 80 | 110.5 | 140 |
| data/stream_sessions.csv | 40 | 81 | 111.5 | 139 |

Training accounts with any positives: 54; mixed-label accounts: 54; all-positive accounts: 0; all-negative accounts: 86. Account positive-rate distribution: `{"max": 0.918918918918919, "mean": 0.04215688244318135, "median": 0.0, "min": 0.0, "n": 140, "p25": 0.0, "p75": 0.008620689655172414, "stdev": 0.17966132046567054}`.

Highest observed account rates (descriptive; small group counts matter):

| Account | Rows | Positive rows | Positive rate |
| --- | --- | --- | --- |
| acct_0071 | 111 | 102 | 0.918919 |
| acct_0015 | 95 | 86 | 0.905263 |
| acct_0003 | 140 | 126 | 0.9 |
| acct_0145 | 94 | 83 | 0.882979 |
| acct_0053 | 128 | 112 | 0.875 |
| acct_0107 | 86 | 74 | 0.860465 |
| acct_0079 | 130 | 5 | 0.0384615 |
| acct_0106 | 80 | 2 | 0.025 |
| acct_0167 | 139 | 3 | 0.0215827 |
| acct_0162 | 96 | 2 | 0.0208333 |

Accounts with positive rate above 50%: 6, containing 583 of 646 positives (90.25%). A holdout needs enough positive-bearing accounts, not just enough rows. Do not choose a split seed based on favorable model results.

Account-disjoint holdout is required by our evaluation policy: a random row split would reuse account profiles. Session/account IDs are excluded from model inputs; ID prefixes also identify the source file. Client version is constant within each observed account and can proxy accounts; this is confirmed structure, not proof that version causes the outcome. OS/channel are not unique account keys (their per-category account coverage is below). Train and stream date ranges overlap, so this is an unseen-account test, not necessarily a future-time test. Keep label out of serving inputs and fit imputers/scalers/encoders only after splitting. Stream label patterns/accuracy cannot be evaluated because labels are absent.

## Univariate label associations (descriptive, no model fit)

Pearson with the binary label is point-biserial correlation. Within-account correlation subtracts each account's feature and label means (not a grouped validation metric). Rank AUC is the exact empirical probability a positive row has a larger value than a negative, with half-credit for ties; a low value indicates inverse association. It is an in-sample diagnostic, **not model performance**. Missing feature values are excluded separately for each feature. Session suffix is included solely as a leakage diagnostic and must not be used as a feature.

| Feature | Valid rows | Mean label=0 | Mean label=1 | Pearson | Within-account Pearson | Rank AUC |
| --- | --- | --- | --- | --- | --- | --- |
| handshake_ms | 15368 | 69.911 | 239.511 | 0.542421 | 0.131674 | 0.937284 |
| retry_count | 15368 | 1.20785 | 3.11455 | 0.334085 | 0.0913995 | 0.862813 |
| sensor_consistency | 14734 | 0.806434 | 0.210564 | -0.503299 | -0.151465 | 0.0409235 |
| session_duration_s | 15368 | 286.561 | 307.056 | 0.0180266 | 0.0169556 | 0.537929 |
| scan_duration_ms | 15368 | 515.704 | 547.776 | 0.0209254 | 0.00567997 | 0.528847 |
| visible_network_count | 15368 | 7.50272 | 6.83437 | -0.0395712 | -0.0261879 | 0.449142 |
| battery_level | 14363 | 0.575882 | 0.587215 | 0.009255 | 0.00528264 | 0.513074 |
| storage_free_ratio | 15368 | 0.420554 | 0.398673 | -0.0262857 | 0.0104995 | 0.45055 |
| ram_used_ratio | 15368 | 0.619674 | 0.647136 | 0.0330543 | 0.0193385 | 0.548514 |
| process_count | 15368 | 116.91 | 129.684 | 0.0763851 | 0.00486212 | 0.610898 |
| step_ratio | 15368 | 0.000402517 | 0.00117927 | 0.296124 | 0.0187931 | 0.828597 |
| hour_of_day | 15368 | 11.5608 | 12.1347 | 0.0166534 | 0.00284588 | 0.523938 |
| noise_a | 15368 | 0.21122 | 0.962616 | 0.0844245 | 0.00219331 | 0.641229 |
| noise_b | 15368 | 49.7786 | 50.968 | 0.00827429 | 0.00887697 | 0.512036 |
| noise_c | 15368 | 0.0190724 | 0.0339814 | 0.00121484 | 0.00832651 | 0.499865 |
| utc_hour | 15368 | 11.9192 | 11.644 | -0.00810256 | -0.00487534 | 0.492383 |
| utc_weekday | 15368 | 2.98798 | 2.91796 | -0.00716944 | -0.00769164 | 0.489998 |
| sensor_count | 15368 | 5.00211 | 4.32043 | -0.111024 | -0.048204 | 0.352906 |
| sensor_n_total | 15368 | 160.116 | 139.173 | -0.0791511 | -0.032618 | 0.389913 |
| sensor_var_mean | 15368 | 1.00566 | 0.760928 | -0.253315 | -0.116968 | 0.179739 |
| sensor_abs_mean | 15368 | 0.798119 | 0.803609 | 0.00391313 | 0.00740597 | 0.500705 |
| permission_count | 15368 | 4.02398 | 4.89164 | 0.115228 | 0.0367851 | 0.654047 |
| ua_major | 15368 | 4.33188 | 5.17183 | 0.146297 | n/a | 0.704722 |
| session_id_suffix | 15368 | 7672.17 | 7941.7 | 0.0121917 | 0.00953679 | 0.517538 |

## Categorical patterns

| Field | Value | Train rows | Train positives | Train positive rate | Train accounts | Stream rows |
| --- | --- | --- | --- | --- | --- | --- |
| connection_type | cellular | 4848 | 202 | 0.0416667 | 140 | 1556 |
| connection_type | ethernet | 644 | 26 | 0.0403727 | 138 | 185 |
| connection_type | unknown | 686 | 22 | 0.03207 | 139 | 184 |
| connection_type | wifi | 9190 | 396 | 0.0430903 | 140 | 2505 |
| os_family | os_a | 8398 | 348 | 0.0414384 | 140 | 2362 |
| os_family | os_b | 5415 | 242 | 0.0446907 | 140 | 1605 |
| os_family | os_c | 1555 | 56 | 0.0360129 | 140 | 463 |
| app_build_channel | beta | 1415 | 64 | 0.0452297 | 140 | 398 |
| app_build_channel | internal | 466 | 23 | 0.0493562 | 134 | 123 |
| app_build_channel | stable | 13487 | 559 | 0.0414473 | 140 | 3909 |

## Numeric redundancy

Pairs with absolute Pearson correlation at least 0.75 (finite paired rows):

| File | Left | Right | Pearson | Paired rows |
| --- | --- | --- | --- | --- |

If the table is empty, no original numeric pair met this screening threshold; nonlinear relationships and structured-field redundancy may still exist. Strong label associations do not alone prove leakage: feature availability and generation timing are unknown. No field can be certified pre-outcome solely from these synthetic files.

## Interpretation of the observed associations

| Diagnostic | Observed train Pearson | Within-account Pearson | Implication (hypothesis) |
| --- | --- | --- | --- |
| handshake_ms | 0.542421 | 0.131674 | Strong association; availability before scoring needs provenance confirmation. |
| sensor_consistency | -0.503299 | -0.151465 | Strong inverse association; retain with missingness handling, verify generation timing. |
| sensor_var_mean | -0.253315 | -0.116968 | Sensor JSON adds measurable marginal signal; summary features are justified. |
| permission_count | 0.115228 | 0.0367851 | Permission-set size is associated with label; preserve without raw-list encoding. |
| step_ratio | 0.296124 | 0.0187931 | Large attenuation after account centering suggests account confounding. |
| ua_major | 0.146297 | n/a | Constant within accounts; grouped evaluation is essential even for coarse version. |
| noise_a | 0.0844245 | 0.00219331 | Marginal association largely disappears after centering; likely account-linked distraction. |
| noise_b | 0.00827429 | 0.00887697 | Weak linear association; no evidence of a useful marginal signal. |
| noise_c | 0.00121484 | 0.00832651 | Weak linear association; no evidence of a useful marginal signal. |

`noise_a` mean changes from 0.242805 in train to -0.405693 in stream. Together with within-account attenuation, this supports conservative exclusion of this field; the generating mechanism remains unknown. Neither exact raw `client_ua` nor serialized sensor JSON is an appropriate categorical feature merely because it has many distinct values.

## Feature strategy and limitations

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

