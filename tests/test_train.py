import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.train import metrics, split_accounts


def test_group_split_is_deterministic_disjoint_and_rejects_one_class():
    frame = pd.DataFrame(dict(account_id=np.repeat([f"a{i}" for i in range(20)], 2), label=[0, 1] * 20))
    train, test = split_accounts(frame)
    again, _ = split_accounts(frame)
    np.testing.assert_array_equal(train, again)
    assert not set(frame.iloc[train].account_id) & set(frame.iloc[test].account_id)
    with pytest.raises(ValueError, match="Both classes"):
        split_accounts(frame.assign(label=0))


def test_metrics_and_invalid_scores():
    result = metrics(np.array([0, 0, 1, 1]), np.array([.1, .8, .7, .9]))
    assert result["confusion_matrix"] == [[1, 1], [0, 2]]
    assert result["recall"] == 1
    with pytest.raises(ValueError, match="Invalid"):
        metrics(np.array([0, 1]), np.array([np.nan, 1.1]))


def test_delivered_artifact_scores_unseen_accounts_in_separate_process():
    artifact = Path("models/risk_pipeline.joblib")
    assert artifact.is_file(), "Run python -m src.train to create the deliverable artifact"
    command = '''
import json, joblib, numpy as np, pandas as pd
model=joblib.load('models/risk_pipeline.joblib')
data=pd.read_csv('data/sessions_train.csv',dtype=str,keep_default_na=False)
test_accounts=model.training_metadata_['splits']['test']['accounts']
train_accounts=model.training_metadata_['splits']['train']['accounts']
assert not set(test_accounts) & set(train_accounts)
sample=data[data.account_id.isin(test_accounts)].head(5).drop(columns='label')
assert len(sample)==5
scores=model.predict_proba(sample)[:,1]
assert np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all()
print(json.dumps({'rows':len(scores),'scores':scores.tolist()}))
'''
    process = subprocess.run([sys.executable, "-c", command], capture_output=True, text=True, check=True)
    assert json.loads(process.stdout)["rows"] == 5
    model = joblib.load(artifact)
    assert model.classes_.tolist() == [0, 1]
    assert model.training_metadata_["configuration"]["threshold"] == .5


def test_delivered_preprocessing_statistics_match_training_partition_only():
    model = joblib.load("models/risk_pipeline.joblib")
    data = pd.read_csv("data/sessions_train.csv", dtype=str, keep_default_na=False)
    accounts = model.training_metadata_["splits"]["train"]["accounts"]
    preprocessor = model.named_steps["preprocessing"]
    raw, _ = preprocessor.named_steps["features"].transform_with_diagnostics(data[data.account_id.isin(accounts)])
    from src.features import NUMERIC_FEATURES
    expected = raw[list(NUMERIC_FEATURES)].median().fillna(0).to_numpy()
    actual = preprocessor.named_steps["columns"].named_transformers_["numeric"].named_steps["imputer"].statistics_
    np.testing.assert_allclose(actual, expected)
