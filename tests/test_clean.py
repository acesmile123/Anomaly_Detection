from scripts.clean import clean


def test_clean_retains_inputs_models_and_unrecognized_outputs(tmp_path):
    (tmp_path / "ASSIGNMENT.md").write_text("fixture")
    for folder in ("data", "models", "outputs", "src/__pycache__"):
        (tmp_path / folder).mkdir(parents=True)
    protected = [tmp_path / "data/source.csv", tmp_path / "models/model.joblib", tmp_path / "outputs/keep.txt"]
    for path in protected:
        path.write_text("keep")
    (tmp_path / "outputs/scored_sessions.csv").write_text("generated")
    clean(tmp_path)
    assert all(path.read_text() == "keep" for path in protected)
    assert not (tmp_path / "outputs/scored_sessions.csv").exists()
    assert not (tmp_path / "src/__pycache__").exists()
