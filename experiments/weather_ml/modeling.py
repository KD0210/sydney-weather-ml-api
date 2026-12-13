"""Time-aware splitting and artifact saving shared by both experiment notebooks."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

TRAIN_END = "2023-12-31"
VAL_END = "2024-12-31"
TEST_END = "2025-12-31"


def time_split(X: pd.DataFrame, y, horizon: int):
    """Train 2020-2023 | Validation 2024 | Test 2025, split on the prediction date.

    The last `horizon` days before each boundary are purged so that no training
    target date falls inside the next period (prevents target-overlap leakage).
    """
    idx = X.index
    tr_end, va_end = pd.Timestamp(TRAIN_END), pd.Timestamp(VAL_END)
    gap = pd.Timedelta(days=horizon)
    tr = idx <= tr_end - gap
    va = (idx > tr_end) & (idx <= va_end - gap)
    te = (idx > va_end) & (idx <= pd.Timestamp(TEST_END) - gap)
    return (X[tr], y[tr]), (X[va], y[va]), (X[te], y[te])


def save_artifact(model_dir: Path, name: str, artifact: dict, metadata: dict) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_dir / f"{name}.joblib")
    metadata = {**metadata, "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (model_dir / f"{name}_metadata.json").write_text(json.dumps(metadata, indent=2, default=float))
