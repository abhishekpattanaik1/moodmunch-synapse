"""Photos installed after a UI render must replace placeholders immediately."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from moodmunch import ui

class TestFoodPhotos(unittest.TestCase):
    def test_new_photo_replaces_cached_placeholder(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(ui, 'ASSET_DIR', Path(directory)):
            self.assertIsNone(ui.photo_uri('new_dish'))
            Image.new('RGB', (20, 20), 'red').save(Path(directory) / 'new_dish.jpg')
            self.assertTrue(ui.photo_uri('new_dish').startswith('data:image/jpeg;base64,'))

    def test_local_curated_photo_precedes_remote_image(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(ui, 'ASSET_DIR', Path(directory)):
            Image.new('RGB', (20, 20), 'green').save(Path(directory) / 'dish.jpg')
            self.assertTrue(ui.photo_uri('dish', 'https://example.com/old.jpg').startswith('data:image/jpeg;base64,'))
