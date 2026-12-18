import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from model import FEATURES, generate_dataset, train_and_evaluate  # noqa: E402


class TestStudentPerformance(unittest.TestCase):
    def test_dataset_shape_and_range(self):
        data = generate_dataset(n=100)
        self.assertEqual(len(data), 100)
        self.assertTrue(data["final_score"].between(0, 100).all())

    def test_model_learns(self):
        _, metrics = train_and_evaluate(generate_dataset())
        self.assertGreater(metrics["R2"], 0.7)
        self.assertLess(metrics["MAE"], 6)

    def test_more_study_predicts_higher_score(self):
        model, _ = train_and_evaluate(generate_dataset())
        base = np.array([[2, 80, 65, 7, 75]], dtype=float)
        harder = np.array([[8, 80, 65, 7, 75]], dtype=float)
        self.assertGreater(model.predict(harder)[0], model.predict(base)[0])
        self.assertEqual(len(FEATURES), 5)


if __name__ == "__main__":
    unittest.main()
