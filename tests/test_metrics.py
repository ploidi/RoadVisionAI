import unittest

from roadvision.metrics import iou, threshold_metrics


class DetectionMetricsTests(unittest.TestCase):
    def test_duplicate_wrong_class_and_weak_detections(self):
        dataset = {
            "categories": [{"id": 1, "name": "pothole"}, {"id": 2, "name": "crack"}],
            "annotations": [
                {"image_id": 1, "category_id": 1, "bbox": [2, 2, 5, 5]},
                {"image_id": 2, "category_id": 1, "bbox": [4, 4, 6, 6]},
            ],
        }
        predictions = [
            {"image_id": 1, "category_id": 1, "bbox": [2, 2, 5, 5], "score": 0.9},
            {"image_id": 1, "category_id": 1, "bbox": [2, 2, 5, 5], "score": 0.8},
            {"image_id": 2, "category_id": 2, "bbox": [4, 4, 6, 6], "score": 0.7},
            {"image_id": 2, "category_id": 1, "bbox": [4, 4, 6, 6], "score": 0.1},
        ]
        result = threshold_metrics(dataset, predictions, 0.25)
        self.assertEqual(result["pothole"], {
            "tp": 1, "fp": 1, "fn": 1, "support": 2,
            "precision": 0.5, "recall": 0.5, "f1": 0.5,
        })
        self.assertEqual(result["crack"]["fp"], 1)
        self.assertIsNone(result["crack"]["f1"])

    def test_iou_uses_intersection_over_union(self):
        self.assertAlmostEqual(iou([0, 0, 2, 2], [1, 0, 2, 2]), 1 / 3)
        self.assertEqual(iou([0, 0, 2, 2], [2, 0, 2, 2]), 0.0)
