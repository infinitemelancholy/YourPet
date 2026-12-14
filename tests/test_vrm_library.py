import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/yourpet/scripts'))
from petgen import vrm_library
from petgen.windows_paths import native, plain


def glb(extension, extras):
    document = {'asset': {'version': '2.0'}, 'extensions': {extension: {'specVersion': '1.0'}}, **extras}
    data = json.dumps(document).encode()
    data += b' ' * (-len(data) % 4)
    return struct.pack('<4sIIII', b'glTF', 2, 20 + len(data), len(data), 0x4e4f534a) + data


class VrmActivationTests(unittest.TestCase):
    def test_collect_owns_outfits_and_preserves_the_correct_retarget(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dist = root/'dist'
            dist.mkdir()
            for name in ('index.html', 'host.js'):
                (dist/name).write_text('viewer')
            packages, fitted = [], []
            for i, actor in enumerate(('solo', 'solo', 'another')):
                key = f'pet{i}'
                model, source, fit = root/'body.vrm', root/'video.vrma', root/'fit.vrma'
                model.write_bytes(glb('VRMC_vrm', {'id': key}))
                reference = dict(sourceSha256='a'*64, sourceFirstPtsMs=0, sourceEndPtsMs=200,
                                 sourceFrames=6, selectedActorFrames={actor: 6})
                animation = dict(animations=[{'channels': []}], rig=key)
                source.write_bytes(glb('VRMC_vrm_animation', dict(animation, extras=dict(referenceMotion=reference))))
                basis = dict(sourceSha256=vrm_library.sha256(source), modelSha256=vrm_library.sha256(model))
                fit.write_bytes(glb('VRMC_vrm_animation', dict(animation, extras=dict(petgenMotionFit=basis))))
                fitted.append(vrm_library.sha256(fit))
                result = vrm_library.build(root/key, [('default', model)], [('dance', 'Dance', source)],
                                           dist, fits=[('default', 'dance', fit)])
                packages.append((key, key.upper(), root/key, result['revision']))
            result = vrm_library.collect(root/'combined', packages, dist=dist)
            _, manifest = vrm_library.verify(root/'combined', result['revision'])
            self.assertEqual([p['outfits'] for p in manifest['pets']], [['pet0.default'], ['pet1.default'], ['pet2.default']])
            self.assertEqual(len(manifest['actions']), 2)
            same, other = manifest['actions'].values()
            self.assertNotEqual(same['label'], other['label'])
            self.assertEqual([v['sha256'] for v in same['fits'].values()], fitted[:2])
            self.assertEqual(vrm_library.motion_for(same, 'pet2.default'), same['motion'])
            self.assertEqual(other['fits']['pet2.default']['sha256'], fitted[2])
            self.assertFalse(any((p/'active.json').exists() for _, _, p, _ in packages))
            with self.assertRaisesRegex(ValueError, 'Duplicate pet'):
                vrm_library.collect(root/'combined', packages[:1]*2, dist=dist)

    def test_multi_pet_wardrobe_is_an_exact_partition(self):
        rows = [('a', 'One', 'day', 'Day'), ('b', 'Two', 'night', 'Night')]
        for partial in (rows[:1], rows+rows[:1], [rows[0], ('a', 'Two', 'night', 'Night')]):
            with self.assertRaises(ValueError):
                vrm_library.group_outfits({'day': {}, 'night': {}}, partial)

    def test_long_chat_folder_keeps_digest_paths_loadable_on_rebuild(self):
        with tempfile.TemporaryDirectory(dir=native(tempfile.gettempdir(), force=True)) as folder:
            root = Path(plain(folder)).resolve()
            dist = root/'dist'
            dist.mkdir()
            for name in ('index.html', 'host.js'):
                (dist/name).write_text('viewer')
            model = root/'actor.vrm'
            model.write_bytes(glb('VRMC_vrm', {}))
            library = root/('p' * (180 - len(str(root))))/'library'
            args = (library, [('look', model)], [], dist)
            release = vrm_library.build(*args)
            self.assertEqual(vrm_library.build(*args), release)
            base, manifest = vrm_library.verify(library, release['revision'])
            asset = base/manifest['outfits']['look']['model']['url']
            self.assertGreater(len(str(asset)), 260)
            self.assertEqual(release['path'], plain(base))
            self.assertEqual(vrm_library.parse_glb(asset, 'VRMC_vrm')['asset']['version'], '2.0')

    def test_outfit_fit_rejects_stale_source_and_preserves_shared_action(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dist = root/'dist'
            dist.mkdir()
            for name in ('index.html', 'host.js'):
                (dist/name).write_text('viewer')
            model, source, fit = (root/name for name in ('actor.vrm','source.vrma','fit.vrma'))
            model.write_bytes(glb('VRMC_vrm', {}))
            animation = {'animations': [{'channels': []}]}
            source.write_bytes(glb('VRMC_vrm_animation', animation))
            basis = {'sourceSha256': vrm_library.sha256(source), 'modelSha256': vrm_library.sha256(model)}
            fit.write_bytes(glb('VRMC_vrm_animation', {**animation,'extras': {'petgenMotionFit': basis}}))
            library = root/'library'
            def build():
                return vrm_library.build(library, [('one', model), ('two', model)], [('dance', 'Dance', source)],
                                         dist=dist, fits=[('one','dance',fit)])
            revision = build()['revision']
            _, manifest = vrm_library.verify(library, revision)
            action = manifest['actions']['dance']
            self.assertEqual(vrm_library.motion_for(action, 'one')['sha256'], vrm_library.sha256(fit))
            self.assertEqual(vrm_library.motion_for(action, 'two')['sha256'], vrm_library.sha256(source))
            source.write_bytes(glb('VRMC_vrm_animation', {**animation, 'extras': {'new': True}}))
            with self.assertRaisesRegex(ValueError, 'different model or source'):
                build()
            self.assertEqual([item.name for item in (library/'releases').iterdir()], [revision])

    def test_motion_extents_are_combined_per_outfit_across_fitted_clips(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dist = root/'dist'
            dist.mkdir()
            for name in ('index.html', 'host.js'):
                (dist/name).write_text('viewer')
            model, source = root/'actor.vrm', root/'source.vrma'
            model.write_bytes(glb('VRMC_vrm', {}))
            animation = {'animations': [{'channels': []}]}
            source.write_bytes(glb('VRMC_vrm_animation', animation))
            basis = {'sourceSha256': vrm_library.sha256(source), 'modelSha256': vrm_library.sha256(model)}
            actions, fits = [], []
            for name, extent in [('spin', [1.48, 1.04]), ('jump', [1.12, 1.35])]:
                path = root/(name+'.vrma')
                meta = dict(petgenMotionFit=basis, petgenMotionExtent=extent)
                path.write_bytes(glb('VRMC_vrm_animation', dict(animation, extras=meta)))
                actions.append((name, name, source))
                fits.append(('wide', name, path))
            library = root/'library'
            release = vrm_library.build(library, [('wide', model), ('other', model)], actions, dist, fits)
            _, manifest = vrm_library.verify(library, release['revision'])
            self.assertEqual(manifest['outfits']['wide']['motionExtent'], [1.48, 1.35])
            self.assertNotIn('motionExtent', manifest['outfits']['other'])

    def test_painted_expressions_are_part_of_the_verified_outfit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dist = root/'dist'
            dist.mkdir()
            (dist/'index.html').write_text('preview')
            (dist/'host.js').write_text('host')
            model, paint = root/'body.vrm', root/'paint.png'
            model.write_bytes(glb('VRMC_vrm', {}))
            Image.new('RGB', (48, 32)).save(paint)
            points = [18, 20, 36, 20, 27, 30, 6, 5, 3]
            library = root/'library'
            release = vrm_library.build(library, [('one', model)], [], dist,
                                        faces={'one': points}, expressions={'one': paint})
            base, manifest = vrm_library.verify(library, release['revision'])
            entry = manifest['outfits']['one']
            self.assertEqual(entry['face'], points)
            frozen = base/entry['expressions']['url']
            self.assertEqual(frozen.read_bytes(), paint.read_bytes())
            frozen.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'resource changed'):
                vrm_library.select(library, release['revision'])

    def test_resource_change_activation_and_rollback(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dist = root / 'dist'
            dist.mkdir()
            (dist/'index.html').write_text('preview')
            (dist/'host.js').write_text('host')
            outfit = root/'actor.vrm'
            motion = root/'dance.vrma'
            outfit.write_bytes(glb('VRMC_vrm', {'extras': {'appearance': 'a'}}))
            motion.write_bytes(glb('VRMC_vrm_animation', {'animations': [{'channels': []}]}))
            library = root/'library'
            def build():
                return vrm_library.build(library, [('look', outfit)], [('dance', 'Dance', motion)], dist)['revision']
            a = build()
            vrm_library.select(library, a)
            outfit.write_bytes(glb('VRMC_vrm', {'extras': {'appearance': 'b'}}))
            b = build()
            self.assertNotEqual(a, b)
            self.assertEqual(b, build())
            self.assertEqual(vrm_library.select(library, b)['previous'], a)
            self.assertEqual(vrm_library.select(library, b)['previous'], a)
            self.assertEqual(vrm_library.select(library)['revision'], a)
            base, manifest = vrm_library.release(library, b)
            (base / manifest['outfits']['look']['model']['url']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'resource changed'):
                vrm_library.select(library, b)
            self.assertEqual(json.loads((library/'active.json').read_bytes())['revision'], a)
