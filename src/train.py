"""Reproducible grouped baseline: python -m src.train. Never reads stream data."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, auc, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from src.features import FEATURE_VERSION, NUMERIC_INPUTS, CATEGORICAL_FEATURES, build_preprocessor

SEED = 42
THRESHOLD = 0.5


def split_accounts(data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if data["account_id"].str.strip().eq("").any():
        raise ValueError("Missing account_id prevents grouped evaluation")
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                       .split(data, groups=data["account_id"]))
    for name, indices in (("train", train), ("test", test)):
        if set(data.iloc[indices]["label"]) != {0, 1}:
            raise ValueError(f"Both classes required in {name}; do not search seeds based on metrics")
    if set(data.iloc[train].account_id) & set(data.iloc[test].account_id):
        raise RuntimeError("Account overlap")
    return train, test


def metrics(y: np.ndarray, scores: np.ndarray) -> dict:
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Invalid probability scores")
    predicted = (scores >= THRESHOLD).astype(int)
    precision, recall, _ = precision_recall_curve(y, scores)
    return dict(average_precision=float(average_precision_score(y, scores)),
                pr_auc_trapezoidal=float(auc(recall, precision)),
                roc_auc=float(roc_auc_score(y, scores)),
                precision=float(precision_score(y, predicted, zero_division=0)),
                recall=float(recall_score(y, predicted, zero_division=0)),
                f1=float(f1_score(y, predicted, zero_division=0)),
                confusion_matrix=confusion_matrix(y, predicted, labels=[0, 1]).tolist())


def train(input_path: Path, model_path: Path, evaluation_path: Path) -> dict:
    if len({p.resolve() for p in (input_path, model_path, evaluation_path)}) != 3:
        raise ValueError("Input, model and evaluation paths must differ")
    data = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    required = {"label", "account_id", "session_id", "sensor_payload", "event_ts",
                "client_ua", "granted_permissions", *NUMERIC_INPUTS, *CATEGORICAL_FEATURES}
    if not required <= set(data):
        raise ValueError(f"Missing training columns: {sorted(required-set(data))}")
    if not data.label.isin(["0", "1"]).all():
        raise ValueError("Labels must be 0 or 1")
    if data.session_id.str.strip().eq("").any() or data.session_id.duplicated().any():
        raise ValueError("Training session IDs must be present and unique")
    data["label"] = data.label.astype(int)
    train_indices, test_indices = split_accounts(data)
    train_data, test_data = data.iloc[train_indices], data.iloc[test_indices]
    X_train, X_test = train_data.drop(columns="label"), test_data.drop(columns="label")
    y_train, y_test = train_data.label.to_numpy(), test_data.label.to_numpy()
    model = Pipeline([("preprocessing", build_preprocessor()),
                      ("classifier", LogisticRegression(class_weight="balanced", solver="lbfgs",
                                                        max_iter=1000, random_state=SEED))])
    # Raw features preserve field recovery events through the configured logger.
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(X_train, y_train)
    scores = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
    dummy = DummyClassifier(strategy="prior").fit(np.zeros((len(y_train), 1)), y_train)
    baseline = dummy.predict_proba(np.zeros((len(y_test), 1)))[:, 1]
    configuration = dict(seed=SEED, splitter="GroupShuffleSplit", test_account_fraction=0.2,
                         threshold=THRESHOLD, threshold_selection="fixed; no search or validation tuning",
                         classifier=model.named_steps["classifier"].get_params(), feature_version=FEATURE_VERSION,
                         input_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
                         source_features_sha256=hashlib.sha256(Path(__file__).with_name("features.py").read_bytes()).hexdigest(),
                         versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                                       sklearn=sklearn.__version__, joblib=joblib.__version__))
    splits = {}
    for name, partition in (("train", train_data), ("test", test_data)):
        account_labels = partition.groupby("account_id").label.agg(["sum", "count"])
        splits[name] = dict(rows=len(partition), accounts=sorted(partition.account_id.unique().tolist()),
                            positive_rows=int(partition.label.sum()), prevalence=float(partition.label.mean()),
                            positive_accounts=int((account_labels["sum"] > 0).sum()),
                            majority_positive_accounts=int((account_labels["sum"] / account_labels["count"] > .5).sum()))
    results = dict(configuration=configuration, splits=splits, account_overlap=0,
                   model=metrics(y_test, scores), prior_baseline=metrics(y_test, baseline),
                   confusion_matrix_order="rows true [0,1], columns predicted [0,1]",
                   artifact_scope="training partition only; no full-data refit")
    # Metadata lives on the single sklearn Pipeline artifact, keeping direct predict_proba API.
    model.training_metadata_ = results
    for path in (model_path, evaluation_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path, compress=3)
    results["artifact_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    evaluation_path.write_text(json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/sessions_train.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/risk_pipeline.joblib"))
    parser.add_argument("--evaluation", type=Path, default=Path("models/evaluation.json"))
    parser.add_argument("--log", type=Path, default=Path("outputs/training_recoveries.jsonl"))
    args = parser.parse_args()
    if args.log.resolve() in {p.resolve() for p in (args.input, args.model, args.evaluation)}:
        parser.error("Log destination must differ from input/model/evaluation")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.WARNING, format="%(message)s", filename=args.log, filemode="w", encoding="utf-8")
    result = train(args.input, args.model, args.evaluation)
    print(json.dumps(dict(event="training_complete", model=args.model.as_posix(), metrics=result["model"]), sort_keys=True))


if __name__ == "__main__":
    main()
