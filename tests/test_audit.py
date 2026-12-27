import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from roadvision.audit import audit


class DatasetAuditTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        Image.new("RGB", (20, 10), "gray").save(self.root / "frame.png")

    def write_csv(self, name, columns, rows):
        path = self.root / name
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows(rows)
        return path

    def manifest(self, rows):
        return self.write_csv(
            "frames.csv", ("path", "group", "split", "annotation", "training_rights"), rows
        )

    def boxes(self, rows=()):
        return self.write_csv(
            "boxes.csv", ("path", "class", "x1", "y1", "x2", "y2"), rows
        )

    def test_folder_names_do_not_create_annotations(self):
        report = audit(self.root)
        self.assertEqual(report["images"], 1)
        self.assertEqual(report["annotation_states"], {"unreviewed": 1})
        self.assertEqual(report["resolution_counts"], {"20x10": 1})
        self.assertEqual(report["issues"], [])

    def test_flags_out_of_bounds_and_group_and_pixel_leakage(self):
        Image.new("RGB", (20, 10), "gray").save(self.root / "copy.bmp")
        manifest = self.manifest([
            ("frame.png", "route-1", "train", "complete", "cleared"),
            ("copy.bmp", "route-1", "test", "complete", "cleared"),
        ])
        boxes = self.boxes([("frame.png", "pothole", 0, 1, 21, 10)])
        report = audit(self.root, manifest, boxes)
        self.assertEqual(
            {issue["code"] for issue in report["issues"]},
            {"invalid_box", "group_overlap", "duplicate_overlap"},
        )
        self.assertEqual(len(report["pixel_duplicates"]), 1)

    def test_cleared_annotated_groups_can_have_true_negative_frames(self):
        Image.new("RGB", (20, 10), "white").save(self.root / "negative.png")
        manifest = self.manifest([
            ("frame.png", "route-1", "train", "complete", "cleared"),
            ("negative.png", "route-2", "validation", "complete", "cleared"),
        ])
        report = audit(
            self.root, manifest, self.boxes([("frame.png", "pothole", 0, 0, 20, 10)])
        )
        self.assertEqual(report["issues"], [])
        self.assertEqual(report["confirmed_boxes_by_split"], {"train": {"pothole": 1}})
        self.assertEqual(report["split_counts"], {"train": 1, "validation": 1})

    def test_does_not_accept_unknown_rights_or_labels_in_test(self):
        manifest = self.manifest([("frame.png", "route-1", "test", "unreviewed", "unknown")])
        report = audit(self.root, manifest, self.boxes())
        self.assertEqual(
            {issue["code"] for issue in report["issues"]},
            {"training_rights_unverified", "annotation_unreviewed"},
        )

    def test_inventory_flags_corrupt_files_and_excludes_symlinks(self):
        (self.root / "broken.jpg").write_bytes(b"not an image")
        (self.root / "alias.png").symlink_to(self.root / "frame.png")
        report = audit(self.root)
        self.assertEqual(report["images"], 1)
        self.assertEqual([issue["code"] for issue in report["issues"]], ["unreadable_image"])
