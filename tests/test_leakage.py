import unittest

from src.leakage import chronological_order_ok, group_overlap, suspicious_target_columns


class LeakageTests(unittest.TestCase):
    def test_target_column_scan(self):
        found = suspicious_target_columns(["title", "fraud_label", "company", "is_fake"], "fraud_label")
        self.assertEqual(found, ["fraud_label", "is_fake"])

    def test_group_overlap(self):
        self.assertEqual(group_overlap(["a", "b"], ["b", "c"]), {"b"})

    def test_time_order(self):
        self.assertTrue(chronological_order_ok(["2024-01-01"], ["2024-02-01"]))
        self.assertFalse(chronological_order_ok(["2024-03-01"], ["2024-02-01"]))


if __name__ == "__main__":
    unittest.main()
