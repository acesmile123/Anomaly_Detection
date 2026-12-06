# Reference outputs

These are saved execution results, included for inspection without rerunning.
They do not replace the runnable pipeline or imply unresolved tests passed.

- scored_sessions.csv: 4,430 source-ordered session IDs and finite risk scores.
- stream_summary.json: summary for the saved scores (500 fallback rows, 516 events).
- errors.jsonl / quarantine.jsonl: recovery details and quarantine outcomes.
- eda_audit.json: dataset audit details.
- training_stdout.json / training_recoveries.jsonl: captured training output/logs.
- final_clean_run.json / final_clean_run.log: earlier clean-run verification evidence.
- repro_validation.log: earlier verification, including actual test failures.

Logs may describe different runs; timings are observations, not benchmarks.
Personal home/workspace paths in .log files are replaced with <USER_HOME> and
<PROJECT_ROOT>; messages/results are otherwise preserved. Text logs/JSON are normalized to UTF-8/LF for inspection. Run/audit/train can overwrite their
corresponding tracked reference outputs. Inspect git diff before committing reruns.
Virtual environments and source-snapshot subdirectories are deliberately excluded.
