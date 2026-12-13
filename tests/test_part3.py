import unittest

import numpy as np

from src.scratch import (
    knn_classify,
    majority_class_baseline,
    mean_baseline,
    stratified_split,
)


class Part3ScratchTests(unittest.TestCase):
    def test_stratified_split_is_disjoint_and_reproducible(self):
        y = np.array([0] * 90 + [1] * 10)
        train_a, test_a = stratified_split(y, test_size=0.2, random_state=42)
        train_b, test_b = stratified_split(y, test_size=0.2, random_state=42)
        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(test_a, test_b)
        self.assertTrue(set(train_a).isdisjoint(set(test_a)))
        self.assertEqual(set(train_a) | set(test_a), set(range(len(y))))
        self.assertAlmostEqual(y[train_a].mean(), y[test_a].mean(), delta=0.03)

    def test_baselines(self):
        pred, accuracy = majority_class_baseline([0, 0, 1], [0, 1])
        np.testing.assert_array_equal(pred, [0, 0])
        self.assertEqual(accuracy, 0.5)

        result = mean_baseline([10, 20], [15, 30])
        self.assertEqual(result["prediction"], 15.0)
        self.assertAlmostEqual(result["mae"], 7.5)

    def test_knn(self):
        X_train = np.array([[0, 0], [0, 1], [10, 10], [10, 11]])
        y_train = np.array(["low", "low", "high", "high"])
        predictions = knn_classify(X_train, y_train, [[0.2, 0.2], [9.9, 10.2]], k=3)
        np.testing.assert_array_equal(predictions, ["low", "high"])


if __name__ == "__main__":
    unittest.main()
