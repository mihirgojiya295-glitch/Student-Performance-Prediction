"""Predict a student's final score from their study habits.

Example:
    python predict.py --study-hours 6 --attendance 90 \
        --previous-score 75 --sleep-hours 7.5 --assignments 95
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))
from model import LinearRegression, generate_dataset, train_and_evaluate  # noqa: E402


def load_model() -> LinearRegression:
    path = Path(__file__).parent / "model.npz"
    model = LinearRegression()
    if path.exists():
        saved = np.load(path)
        model.weights_, model.mean_, model.std_ = saved["weights"], saved["mean"], saved["std"]
    else:  # train on the fly if the saved model is missing
        model, _ = train_and_evaluate(generate_dataset())
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-hours", type=float, required=True)
    parser.add_argument("--attendance", type=float, required=True, help="percent 0-100")
    parser.add_argument("--previous-score", type=float, required=True, help="0-100")
    parser.add_argument("--sleep-hours", type=float, required=True)
    parser.add_argument("--assignments", type=float, required=True, help="percent 0-100")
    args = parser.parse_args()

    features = np.array(
        [[args.study_hours, args.attendance, args.previous_score,
          args.sleep_hours, args.assignments]]
    )
    score = float(load_model().predict(features)[0])
    print(f"Predicted final score: {score:.1f} / 100")


if __name__ == "__main__":
    main()
