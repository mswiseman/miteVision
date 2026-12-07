"""Run from repository root: python -m unittest discover -s inference -p 'test_counts_report.py'."""
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from counts_report import iter_input_images, model_class_names, relative_image_path, validate_directories, wide_columns, wide_row


class CountsReportTests(unittest.TestCase):
    def row(self, classes, **kwargs):
        return wide_row(classes, model_version=210, image_path='input/rep1/leaf.jpg',
                        base_dir='input', date_subdirectory='Unknown', dpi_label=None,
                        confidence_threshold=0.5, **kwargs)

    def test_partial_and_zero_counts(self):
        classes = model_class_names({2: 'Viable_egg', 0: 'Adult_female', 1: 'Immature'})
        self.assertEqual(classes, ['Adult_female', 'Immature', 'Viable_egg'])
        partial = self.row(classes, counts={'Viable_egg': 7}, output_image='result.jpg')
        empty = self.row(classes, counts={})
        self.assertEqual((partial['Adult_female'], partial['Immature'], partial['Viable_egg'], partial['Total_detections']), (0, 0, 7, 7))
        self.assertEqual(empty['Status'], 'ok')
        self.assertEqual(empty['Total_detections'], 0)
        self.assertTrue(all(empty[name] == 0 for name in classes))
        self.assertEqual(empty['Image_relative_path'], 'rep1/leaf.jpg')

    def test_error_counts_blank_in_csv(self):
        classes = ['Adult_female', 'Immature', 'Viable_egg']
        row = self.row(classes, error='OSError: corrupt image')
        f = io.StringIO()
        writer = csv.DictWriter(f, fieldnames=wide_columns(classes))
        writer.writeheader()
        writer.writerow(row)
        f.seek(0)
        actual = next(csv.DictReader(f))
        self.assertEqual(actual['Status'], 'error')
        self.assertEqual(actual['Error'], 'OSError: corrupt image')
        self.assertEqual(actual['Total_detections'], '')
        self.assertTrue(all(actual[name] == '' for name in classes))
        self.assertEqual(actual['Output_image'], '')

    def test_model_classes_dynamic(self):
        for classes in (['Adult_female', 'Immature', 'Viable_egg'],
                        ['Adult_female', 'Adult_male', 'Immature', 'Viable_egg'],
                        ['Adult_female', 'Adult_male', 'Dead_mite', 'Immature', 'Viable_egg']):
            self.assertEqual(model_class_names(classes), classes)
            self.assertEqual(set(self.row(classes, counts={})), set(wide_columns(classes)))
        with self.assertRaises(ValueError):
            self.row(['Adult_female'], counts={'unexpected': 1})

    def test_nested_paths_and_excluded_output(self):
        with TemporaryDirectory() as d:
            root = Path(d) / 'input'
            output = root / 'results'
            for relative in ('rep1/leaf.jpg', 'rep2/leaf.jpg', 'rep2/leaf.PNG', 'results/old.jpg', 'ignore.txt', '.hidden.jpg'):
                p = root / relative
                p.parent.mkdir(parents=True, exist_ok=True)
                p.touch()
            validate_directories(root, output)
            paths = [relative_image_path(p, root) for p in iter_input_images(root, output)]
            self.assertEqual(paths, ['rep1/leaf.jpg', 'rep2/leaf.PNG', 'rep2/leaf.jpg'])
            for invalid in (root, root.parent):
                with self.assertRaises(ValueError):
                    validate_directories(root, invalid)
            with self.assertRaises(ValueError):
                validate_directories(root / 'missing', output)


if __name__ == '__main__':
    unittest.main()
