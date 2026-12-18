# Student Performance Prediction

Predicts a student's final score (0–100) from study habits using **multiple linear regression implemented from scratch with NumPy** — no machine-learning library is used for the model itself.

## What it does

- Generates a realistic synthetic dataset of 600 students (`data/students.csv`)
- Features: study hours/day, attendance %, previous score, sleep hours, assignments completed %
- Standardises features, then learns weights with the normal equation
- Evaluates on a held-out 20% test set
- Ranks which habits influence the score most
- Includes a command-line predictor for new students

## Results

| Metric | Value |
|---|---|
| MAE | 3.34 |
| RMSE | 4.15 |
| R² | 0.807 |

Study hours and previous score are the strongest predictors, followed by attendance.

## How to run

```bash
pip install -r requirements.txt
python src/model.py
python predict.py --study-hours 6 --attendance 90 --previous-score 75 --sleep-hours 7.5 --assignments 95
# Predicted final score: 95.2 / 100
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## Project structure

```
├── src/model.py        # dataset generation, model, training, evaluation
├── predict.py          # CLI to predict a new student's score
├── data/students.csv   # generated dataset
├── metrics.json        # test metrics
└── tests/              # unit tests
```

## Concepts used

Linear regression · normal equation · feature standardisation · train/test split · MAE, RMSE, R²

## Future improvements

- Train on a real student dataset
- Compare with Ridge regression and Random Forest
- Add a small web interface

---

Built by [Mihir Gojiya](https://github.com/mihirgojiya295-glitch) — B.Tech CSE (AI), Parul University, 2026.
