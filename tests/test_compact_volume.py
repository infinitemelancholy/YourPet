import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/yourpet/scripts'))
from petgen.sheet_model import volume


class CompactVolumeTest(unittest.TestCase):
    def test_thick_ink_does_not_form_a_band_around_a_mitten(self):
        tile = np.zeros((200, 160, 4), dtype=np.uint8)
        y, x = np.ogrid[:200, :160]
        radius = np.hypot(x-80, y-100)
        tile[radius <= 75] = [32, 18, 22, 255]
        tile[radius < 67] = [210, 155, 90, 255]
        # Retain the darker ornament within the painted surface.
        tile[radius < 16] = [32, 18, 22, 255]
        part = dict(id='leftArm', crop=[0, 0, 160, 200], placement=[0, 0, 160, 200],
                    thickness=.7, centerDepth=0.)
        mesh = volume(tile, part, 200)
        for face in ('front_rgba', 'back_rgba'):
            self.assertEqual(mesh[face][100, 80, 0], 32)
            self.assertGreater(mesh[face][100, 6, 0], 200)
        self.assertGreater(mesh['side_rgba'][75, :, 0].min(), 180)

    def test_split_tips_keep_local_depth_and_paint_across_mismatched_views(self):
        atlas = np.zeros((128, 256, 4), dtype=np.uint8)
        y, x = np.ogrid[:128, :128]
        shell = (x-64)**2 + (y-78)**2 < 48**2
        tips = (y < 62) & (np.abs(np.abs(x-64)-33) < 6)
        atlas[:, :128][shell | tips] = [210, 100, 80, 255]
        atlas[:, 128:][shell | ((y < 58) & (np.abs(x-64) < 12))] = [80, 100, 210, 255]
        part = dict(id='body', crop=[0, 0, 128, 128], rearCrop=[128, 0, 256, 128],
                    placement=[0, 0, 128, 128], thickness=1., centerDepth=0.)
        mesh = volume(atlas, part, 128)
        x, y, z = mesh['positions'].T
        self.assertLess(np.max(np.abs(z[y < 20])), 8.)
        self.assertGreater(np.ptp(z), 80.)
        for side in ('front_rgba', 'back_rgba'):
            self.assertTrue(np.all(mesh[side][shell | tips, 3] == 255))
        self.assertEqual(mesh['back_rgba'][78, 64, 2], 210)
