import csv
import unittest
from io import StringIO

from roadvision.coco import convert_boxes


class CocoConversionTests(unittest.TestCase):
    def test_preserves_out_of_bounds_and_degenerate_geometry_for_audit(self):
        output = StringIO()
        convert_boxes(
            {
                "images": [{"id": 8, "file_name": "sequence/frame.jpg"}],
                "categories": [{"id": 0, "name": "pothole"}],
                "annotations": [
                    {"image_id": 8, "category_id": 0, "bbox": [-2, 3, 10, 5]},
                    {"image_id": 8, "category_id": 0, "bbox": [2, 3, 0, 5]},
                ],
            },
            output,
        )
        output.seek(0)
        self.assertEqual(list(csv.reader(output)), [
            ["path", "class", "x1", "y1", "x2", "y2"],
            ["sequence/frame.jpg", "pothole", "-2", "3", "8", "8"],
            ["sequence/frame.jpg", "pothole", "2", "3", "2", "8"],
        ])
