import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import download_models as dm
from mitevision import summarize, summarize_leaf_area


class BatchTests(unittest.TestCase):
    def test_cutoff_is_inclusive(self):
        result = summarize([.25, .5, .75], .5)
        self.assertAlmostEqual(result['Positive_patches_pct'], 200/3)
        self.assertEqual(result['Mean_damage_probability'], .5)

    def test_empty_mask_is_not_zero_damage(self):
        with self.assertRaises(ValueError):
            summarize([], .5)

    def test_leaf_area_excludes_background_and_includes_threshold(self):
        mask = np.array([[True, True, False]])
        scores = np.array([[.5, .25, .99]])
        result = summarize_leaf_area(mask, mask, scores, .5)
        self.assertEqual(result['Leaf_area_px'], 2)
        self.assertEqual(result['Flagged_leaf_area_px'], 1)
        self.assertEqual(result['Scored_leaf_area_pct'], 100)
        self.assertEqual(result['Estimated_leaf_damage_pct'], 50)

    def test_partial_coverage_leaves_full_leaf_estimate_blank(self):
        mask = np.array([[True, True, False]])
        scored = np.array([[True, False, False]])
        result = summarize_leaf_area(mask, scored, np.ones((1, 3)), .5)
        self.assertEqual(result['Scored_leaf_area_pct'], 50)
        self.assertEqual(result['Flagged_scored_leaf_area_pct'], 100)
        self.assertIsNone(result['Estimated_leaf_damage_pct'])

    def test_automatic_mask_finds_textured_foreground(self):
        from leaf_damage.leaf_mask import focus_leaf_mask

        image = np.full((640, 640, 3), 100, dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, 'no foreground leaf'):
            focus_leaf_mask(image)
        image[80:560, 80:560] = np.random.default_rng(0).integers(
            0, 255, size=(480, 480, 3), dtype=np.uint8)
        mask = focus_leaf_mask(image)
        self.assertEqual(mask.shape, image.shape[:2])
        self.assertTrue(mask[320, 320])
        self.assertFalse(mask[0, 0])

    def test_download_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            with patch.object(dm, 'urlopen', return_value=io.BytesIO(b'bad')):
                with self.assertRaises(ValueError):
                    dm.download('v210', dest)
            self.assertFalse(list(dest.iterdir()))
            with patch.dict(dm.MODELS, {'demo': ('demo.pt','900150983cd24fb0d6963f7d28e17f72')}):
                with patch.object(dm, 'urlopen', return_value=io.BytesIO(b'abc')) as get:
                    dm.download('demo', dest)
                    dm.download('demo', dest)
                    get.assert_called_once()

    def test_all_uses_inference_paths(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(dm, 'ROOT', Path(tmp)):
            with patch.object(dm, 'urlopen', side_effect=lambda *a, **kw: io.BytesIO(b'abc')) as get, \
                 patch.object(dm, 'digest', side_effect=lambda path, *a: dict([*dm.MODELS.values(), dm.VGG])[path.name]):
                dm.main(['--all'])
                self.assertEqual(get.call_count, 4)
                for name, _ in [*dm.MODELS.values(), dm.VGG]:
                    folder = 'leaf_damage/weights' if name == dm.VGG[0] else 'models'
                    self.assertTrue((Path(tmp)/folder/name).is_file())
                    get.assert_any_call(f'https://zenodo.org/records/24942094/files/{name}?download=1', timeout=90)
                dm.main(['--model', 'vgg16', '--output', tmp])
                self.assertTrue((Path(tmp)/dm.VGG[0]).is_file())
