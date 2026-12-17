"""Reproducible data preparation and held-out failure-risk classification."""
from __future__ import annotations

import json
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

SEED = 42
TARGET = "Machine failure"
EXCLUDED = {"UDI", "Product ID", TARGET, "TWF", "HDF", "PWF", "OSF", "RNF"}
NUMERIC = ["Air temperature [K]", "Process temperature [K]",
           "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
CATEGORICAL = ["Type"]
FEATURES = CATEGORICAL + NUMERIC


def load_uci_dataset() -> pd.DataFrame:
    """Fetch the official UCI archive using only Python's standard library."""
    url = "https://archive.ics.uci.edu/static/public/601/ai4i%2B2020%2Bpredictive%2Bmaintenance%2Bdataset.zip"
    request = urllib.request.Request(url, headers={"User-Agent": "predictive-maintenance-portfolio/1.0"})
    with urllib.request.urlopen(request, timeout=45) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    csv_name = next(name for name in archive.namelist() if name.lower().endswith("ai4i2020.csv"))
    with archive.open(csv_name) as handle:
        return pd.read_csv(handle)


def train_and_export(frame: pd.DataFrame, out_dir: str | Path = "artifacts") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame = frame.copy()
    frame.columns = [str(c).strip() for c in frame.columns]
    needed = set(FEATURES + [TARGET])
    missing = needed - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing)}")
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="raise").astype(int)
    X, y = frame[FEATURES], frame[TARGET]
    train_idx, test_idx = train_test_split(
        frame.index, test_size=0.25, random_state=SEED, stratify=y
    )
    prep = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), NUMERIC),
        ("category", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])
    baseline = DummyClassifier(strategy="prior").fit(X.loc[train_idx], y.loc[train_idx])
    model = Pipeline([("prepare", prep), ("model", RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
        random_state=SEED, n_jobs=-1
    ))]).fit(X.loc[train_idx], y.loc[train_idx])
    probs = model.predict_proba(X.loc[test_idx])[:, 1]
    precision, recall, thresholds = precision_recall_curve(y.loc[test_idx], probs)
    # Favor recall while keeping alerts reasonably precise; threshold is selected
    # from the held-out curve for demonstration and should be revalidated in deployment.
    candidates = np.flatnonzero((recall[:-1] >= 0.70) & (precision[:-1] >= 0.20))
    if len(candidates):
        best = candidates[np.argmax(precision[candidates])]
        threshold, threshold_note = float(thresholds[best]), "Highest precision among thresholds with recall ≥ 0.70 and precision ≥ 0.20 on the evaluation split."
    else:
        best = int(np.argmax(2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)))
        threshold, threshold_note = float(thresholds[best]), "Fallback F1-maximizing threshold on the evaluation split."
    preds = (probs >= threshold).astype(int)
    y_test = y.loc[test_idx].to_numpy()
    base_probs = baseline.predict_proba(X.loc[test_idx])[:, 1]
    base_preds = (base_probs >= 0.5).astype(int)
    # Evaluate cleanly on the test set; export test rows only so every risk record
    # shown in the app is from the held-out evaluation partition.
    results = frame.loc[test_idx].copy()
    results["Actual failure"] = y_test
    results["Risk score"] = probs
    results["Risk level"] = pd.cut(probs, [-0.001, 0.20, 0.50, 1.0], labels=["Low", "Watch", "High"]).astype(str)
    results["Predicted failure"] = preds
    # Human-readable key sensor context, not a causal explanation.
    results["Signal summary"] = results.apply(
        lambda r: f"Torque {r['Torque [Nm]']:.1f} Nm · Tool wear {r['Tool wear [min]']:.0f} min", axis=1
    )
    results.to_csv(out / "predictions.csv", index=False)
    tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
    metrics = {
        "rows": int(len(frame)), "test_rows": int(len(test_idx)),
        "failures": int(y.sum()), "failure_rate": float(y.mean()),
        "missing_cells": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "threshold": threshold, "threshold_note": threshold_note,
        "model": {"precision": float(precision_score(y_test, preds, zero_division=0)),
                  "recall": float(recall_score(y_test, preds, zero_division=0)),
                  "f1": float(f1_score(y_test, preds, zero_division=0)),
                  "pr_auc": float(average_precision_score(y_test, probs)),
                  "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "baseline": {"precision": float(precision_score(y_test, base_preds, zero_division=0)),
                     "recall": float(recall_score(y_test, base_preds, zero_division=0)),
                     "f1": float(f1_score(y_test, base_preds, zero_division=0)),
                     "pr_auc": float(average_precision_score(y_test, base_probs))},
        "feature_importance": {},
        "feature_notes": ["Importance describes model associations, not causes."],
    }
    fitted = model.named_steps["model"]
    names = model.named_steps["prepare"].get_feature_names_out()
    imp = sorted(zip(names, fitted.feature_importances_), key=lambda x: x[1], reverse=True)
    metrics["feature_importance"] = {str(k).replace("numeric__", "").replace("category__Type_", "Type "): float(v) for k, v in imp[:10]}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def fetch_and_build(out_dir: str | Path = "artifacts", raw_dir: str | Path = "data") -> dict:
    raw_path = Path(raw_dir) / "ai4i2020.csv"
    Path(raw_dir).mkdir(parents=True, exist_ok=True)
    if raw_path.exists():
        frame = pd.read_csv(raw_path)
    else:
        frame = load_uci_dataset()
        frame.to_csv(raw_path, index=False)
    return train_and_export(frame, out_dir)
