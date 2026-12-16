import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/yourpet/scripts'))
from petgen.image_model import build
from petgen.vrm_library import parse_glb
from petgen.sheet_model import register_compact, volume


class CompactVolumeTest(unittest.TestCase):
    def test_wide_sleeves_stay_attached_when_the_arms_point_outward(self):
        y, x = np.ogrid[:200, :200]
        disk = (x-99.5)**2 + (y-99.5)**2 < 100**2
        mask = np.ones((280, 400), bool)
        mask[:200] = np.hstack((disk, disk))
        boxes = [[0, 0, 200, 200], [200, 0, 400, 200]]
        boxes.extend([i, 200, i+72, 280] for i in range(0, 400, 100))
        with TemporaryDirectory() as tmp:
            sheet, parts, vrm = (Path(tmp)/name for name in ('sheet.png', 'parts.json', 'body.vrm'))
            Image.fromarray((mask[:, :, None]*[210, 150, 88, 255]).astype(np.uint8)).save(sheet)
            register_compact(sheet, parts, .4, .8, .24, layout=(mask, boxes))
            build(parts, vrm)
            doc = parse_glb(vrm, 'VRMC_vrm')
        bounds = {m['name']: doc['accessors'][m['primitives'][0]['attributes']['POSITION']]
                  for m in doc['meshes']}
        # In the exported T pose, compare each cap with the cross-section
        # of the rounded shell at the arm's depth, not its widest point.
        radius, _, depth = bounds['body']['max']
        for arm in (bounds['leftArm'], bounds['rightArm']):
            z = (arm['min'][2]+arm['max'][2])*.5
            rim = radius*np.sqrt(1-(z/depth)**2)
            self.assertLess(min(abs(arm['min'][0]), abs(arm['max'][0])), rim)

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
