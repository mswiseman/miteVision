import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import download_models as dm
from mitevision import summarize


class BatchTests(unittest.TestCase):
    def test_cutoff_is_inclusive(self):
        result = summarize([.25, .5, .75], .5)
        self.assertAlmostEqual(result['Positive_patches_pct'], 200/3)
        self.assertEqual(result['Mean_damage_probability'], .5)

    def test_empty_mask_is_not_zero_damage(self):
        with self.assertRaises(ValueError):
            summarize([], .5)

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
