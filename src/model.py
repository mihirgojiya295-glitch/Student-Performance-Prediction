"""Student performance prediction using linear regression built with NumPy.

The model predicts a student's final score (0-100) from study habits.
No machine-learning library is used for the model itself: the weights are
learned with the normal equation, so every step is visible and explainable.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "study_hours_per_day",
    "attendance_percent",
    "previous_score",
    "sleep_hours",
    "assignments_completed_percent",
]
TARGET = "final_score"


def generate_dataset(n: int = 600, seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic dataset of student study habits."""
    rng = np.random.default_rng(seed)
    study = rng.normal(4.5, 1.8, n).clip(0.5, 10)
    attendance = rng.normal(78, 14, n).clip(35, 100)
    previous = rng.normal(65, 15, n).clip(20, 100)
    sleep = rng.normal(7, 1.1, n).clip(4, 10)
    assignments = rng.normal(75, 18, n).clip(10, 100)

    score = (
        8
        + 3.4 * study
        + 0.22 * attendance
        + 0.34 * previous
        + 1.1 * sleep
        + 0.14 * assignments
        + rng.normal(0, 4.5, n)
    ).clip(0, 100)

    return pd.DataFrame(
        {
            "study_hours_per_day": study.round(2),
            "attendance_percent": attendance.round(1),
            "previous_score": previous.round(1),
            "sleep_hours": sleep.round(2),
            "assignments_completed_percent": assignments.round(1),
            TARGET: score.round(1),
        }
    )


class LinearRegression:
    """Multiple linear regression solved with the normal equation."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegression":
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        X_scaled = (X - self.mean_) / self.std_
        X_bias = np.column_stack([np.ones(len(X)), X_scaled])
        # Normal equation: w = (X^T X)^-1 X^T y  (pinv for numerical safety)
        self.weights_ = np.linalg.pinv(X_bias.T @ X_bias) @ X_bias.T @ y
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_scaled = (X - self.mean_) / self.std_
        X_bias = np.column_stack([np.ones(len(X)), X_scaled])
        return np.clip(X_bias @ self.weights_, 0, 100)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "R2": round(r2, 3)}


def train_and_evaluate(data: pd.DataFrame, seed: int = 42) -> tuple[LinearRegression, dict]:
    shuffled = data.sample(frac=1, random_state=seed).reset_index(drop=True)
    split = int(len(shuffled) * 0.8)
    train, test = shuffled.iloc[:split], shuffled.iloc[split:]

    model = LinearRegression().fit(
        train[FEATURES].to_numpy(dtype=float), train[TARGET].to_numpy(dtype=float)
    )
    metrics = evaluate(
        test[TARGET].to_numpy(dtype=float),
        model.predict(test[FEATURES].to_numpy(dtype=float)),
    )
    return model, metrics


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data = generate_dataset()
    data_path = root / "data" / "students.csv"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(data_path, index=False)

    model, metrics = train_and_evaluate(data)
    print("Test metrics:", json.dumps(metrics))
    print("\nFeature influence (standardised weights):")
    for name, weight in sorted(
        zip(FEATURES, model.weights_[1:]), key=lambda pair: -abs(pair[1])
    ):
        print(f"  {name:<34} {weight:+.2f}")

    np.savez(
        root / "model.npz",
        weights=model.weights_,
        mean=model.mean_,
        std=model.std_,
    )
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved dataset to {data_path} and model to {root / 'model.npz'}")


if __name__ == "__main__":
    main()
