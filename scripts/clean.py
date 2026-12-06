"""Remove only named generated artifacts; retain source CSVs, models and venvs."""
from pathlib import Path
import shutil

OUTPUTS = (
    "eda_audit.json", "scored_sessions.csv", "errors.jsonl", "quarantine.jsonl",
    "stream_summary.json", "training_recoveries.jsonl", "training_stdout.json",
)


def clean(root: Path) -> None:
    root = root.resolve()
    if not (root / "ASSIGNMENT.md").is_file():
        raise ValueError("Run clean from the project root")
    files = [root / "outputs" / name for name in OUTPUTS]
    directories = [root / name for name in (".pytest_cache", "src/__pycache__", "tests/__pycache__", "scripts/__pycache__")]
    # Validate every target before deleting anything. Refuse symlinks/junctions
    # whose resolved target is outside the workspace, including parent links.
    for target in files + directories:
        resolved = target.resolve()
        if not resolved.is_relative_to(root) or resolved == root or target.is_symlink():
            raise ValueError(f"Unsafe cleanup target: {target.name}")
    for target in files:
        if target.is_file():
            target.unlink()
    for target in directories:
        if target.is_dir():
            shutil.rmtree(target)


if __name__ == "__main__":
    clean(Path.cwd())
    print("Removed known generated outputs/caches; retained models, data and environments.")
