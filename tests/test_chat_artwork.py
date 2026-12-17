import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/yourpet/scripts'))
from petgen import project, sheet_model, wardrobe
from petgen.chat import _previous_artwork
from petgen.face_landmarks import locate
from petgen.face_topology import eyelids
from petgen.sheet_proportions import _compact, _compact_base, _hair, _inset_bounds, _standing, _visible_tip, view_sections
from petgen.sheet_rig import humanoid_skeleton, seat_collar


class ChatArtworkTest(unittest.TestCase):
    def test_neck_clearance_preserves_low_collars_shoulders_and_hem(self):
        for chin in (.26, .43):
            rig = humanoid_skeleton(chin)
            jaw = 1000*chin
            center = rig['neck'][0]
            panel = np.array([[center, jaw-3, 14], rig['leftUpperArm'],
                              [center, 800, 30], rig['rightUpperArm']], dtype=float)
            original = panel.copy()
            seat_collar(panel, rig, 1000)
            self.assertGreater(panel[0, 1], jaw)
            self.assertLess(panel[0, 1], rig['leftUpperArm'][1])
            np.testing.assert_array_equal(panel[1:], original[1:])
            panel[0, 1] = jaw+20
            low = panel.copy()
            seat_collar(panel, rig, 1000)
            np.testing.assert_array_equal(panel, low)

    def test_new_artwork_needs_a_distinct_rear_reference(self):
        from petgen.chat import run

        with TemporaryDirectory() as temp:
            root = Path(temp)
            image = root/'front.png'
            Image.new('RGB', (96, 144), 'ivory').save(image)
            clip = root/'motion.mp4'
            clip.write_bytes(b'')
            result = run(image, clip, workspace=root/'project')
            self.assertEqual(result, {'status': 'needs_back', 'required': ['back']})
            with self.assertRaisesRegex(ValueError, 'separate rear'):
                run(image, clip, back=image, workspace=root/'project')

    def test_detail_references_survive_a_later_profile_in_the_same_project(self):
        import json
        from petgen.chat import run

        with TemporaryDirectory() as temp:
            root = Path(temp)
            job = root/'project'
            front, badge, hair, profile = (root/(name+'.png') for name in ('front', 'badge', 'hair', 'profile'))
            for path, colour in zip((front, badge, hair, profile), ('blue', 'yellow', 'green', 'red')):
                Image.new('RGB', (24, 32), colour).save(path)
            clip = root/'motion.mp4'
            clip.touch()
            result = run(front, clip, workspace=job, details=[badge, hair, front, badge])
            self.assertEqual(result['status'], 'needs_back')
            state = job/'chat.json'
            views = json.loads(state.read_bytes())['sourceViews']
            self.assertEqual(len(views), 2)
            run(front, clip, workspace=job, side=profile, details=[hair, badge])
            updated = json.loads(state.read_bytes())['sourceViews']
            self.assertEqual(updated, dict(views, side='character-'+project.sha256(profile)[:16]))
            with self.assertRaisesRegex(ValueError, 'replace'):
                run(front, clip, workspace=job, side=hair)
            self.assertEqual(json.loads(state.read_bytes())['sourceViews'], updated)

    def test_outer_cloth_keeps_source_colours_and_excludes_surroundings(self):
        with TemporaryDirectory() as temp:
            file = Path(temp)/'rear.png'
            pixels = np.full((120, 100, 3), 255, dtype=np.uint8)
            pixels[10:110, 20:80] = [30, 70, 90]
            pixels[39:62, 33:47] = 255
            pixels[43, 47] = [227, 68, 21]
            Image.fromarray(pixels).save(file)
            isolated = sheet_model.outer_texture(file)
            self.assertEqual(isolated.shape, (100, 60, 4))
            self.assertEqual(isolated[30, 18].tolist(), [255]*4)
            region = [[30, 12], [70, 12], [55, 90], [45, 90]]
            cloth = sheet_model.outer_texture(file, region)
            self.assertEqual(cloth[31, 17].tolist(), [227, 68, 21, 255])
            self.assertEqual(cloth[-1, 0, 3], 0)
            # When a fold exposes the lining between two visible strips,
            # no triangle may interpolate across the gap into the lining.
            cloth[46:, 15:22, 3] = 0
            chart = sheet_model.outer_chart(cloth)
            self.assertTrue(np.all(chart[:, :, 3] == 255))
            self.assertTrue(np.any(np.all(chart[:, :, :3] == [227, 68, 21], axis=2)))
            with self.assertRaisesRegex(ValueError, 'rear reference'):
                sheet_model.outer_texture(file, [[-1, 0], [2, 0], [1, 6]])

    def test_rear_attachment_uses_visible_bounds_and_oriented_profile(self):
        from petgen.sheet_attachment import rear_volume

        with TemporaryDirectory() as tmp:
            file = Path(tmp)/'pair.png'
            art = np.zeros((200, 240, 4), np.uint8)
            art[94:134, 40:60] = [32, 80, 116, 255]
            art[90:130, 150:206] = [212, 95, 20, 255]
            art[90:110, 150:172] = 0
            Image.fromarray(art).save(file)
            spec = dict(backAxis=50, backTop=0, backHeight=200, sideHeight=200, facing='left',
                        back=[[32, 88], [66, 88], [66, 140], [32, 140]],
                        side=[[149, 89], [208, 89], [208, 130], [149, 130]])
            garment = np.array([[100., y, -22.] for y in range(90, 140)])
            region = rear_volume(file, file, spec, 200., garment)
            x, y, z = region['positions'].T
            self.assertAlmostEqual((x.max()+x.min())/2, 100., delta=.5)
            self.assertAlmostEqual(y.min(), 94., delta=.5)
            self.assertGreater(z[y>120].max(), z[y<105].max()+15.)
            faces = region['triangles']
            edges = np.vstack([faces[:, [i, (i+1)%3]] for i in range(3)])
            _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
            self.assertTrue((counts==2).all())
            a, b, c = region['positions'][faces].transpose(1, 0, 2)
            self.assertGreater(np.sum(a*np.cross(b, c)), 0.)
            art[:, 150:206] = art[:, 150:206][:, ::-1].copy()
            Image.fromarray(art).save(file)
            right = rear_volume(file, file, dict(spec, facing='right'), 200., garment)
            np.testing.assert_allclose(right['positions'], region['positions'])
            self.assertEqual(set(region['face_material']), {0, 1})

    def test_refined_face_stays_closed_and_has_independent_muscle_fields(self):
        from petgen.image_volume import build_layer_volume
        from petgen.sheet_expression import expression_offsets

        y,x = np.indices((120,160))
        tile = np.full((120,160,4),255,np.uint8)
        tile[:,:,3] = 255*(((x-80)/72)**2+((y-60)/56)**2<1.)
        layer = build_layer_volume(tile,0.,.25,sample_step=3.,detail=(x<79)&(y>45))
        faces = layer['triangles']
        directed = np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
        edges,counts = np.unique(np.sort(directed,axis=1),axis=0,return_counts=True)
        self.assertTrue((counts==2).all())
        self.assertEqual(len(np.unique(directed,axis=0)), 2*len(edges))
        uv = layer['uv']*[160,120]
        fields = expression_offsets(layer,uv,[51,61,109,61,80,88,18,14,9],np.ones(2))
        self.assertGreater(fields['cheekPuff'][:,2].max(), 0.)
        self.assertGreater(fields['aa'][:,1].max(), 0.)
        self.assertLess(fields['mouthSmileRight'][:,1].min(), 0.)
        self.assertTrue(fields['blinkRight'][uv[:,0]<80].any())
        self.assertFalse(fields['blinkRight'][uv[:,0]>80].any())
        unpainted = np.setdiff1d(np.arange(len(uv)),faces[layer['face_material']==0])
        for delta in fields.values():
            self.assertTrue(np.isfinite(delta).all())
            self.assertFalse(delta[unpainted].any())

    def test_flared_top_does_not_stretch_to_the_trouser_cuffs(self):
        from petgen.sheet_proportions import _humanoid

        # The same silhouette can be wide trousers under a top or a long skirt.
        solid = np.zeros((400, 160), bool)
        solid[48:304, 32:128] = True
        solid[304:360, 58:102] = True
        pose = dict(original=.12, chin=.30, hip=.45, ankles=[.90, .90])
        image = np.zeros((*solid.shape, 3), np.uint8)

        def hem(chest):
            panel = np.zeros((200, 160), bool)
            panel[:, 80-chest//2:80+chest//2] = True
            panel[130:] = True
            return _humanoid(image, solid, panel, pose)[1]

        self.assertAlmostEqual(hem(124), .5975)
        self.assertAlmostEqual(hem(80), .809, delta=.004)

    def test_reference_lengths_follow_the_body_below_the_stylized_chin(self):
        def pose(knee, wrist):
            points = {}
            for side, sign in [('left', 1), ('right', -1)]:
                for name,x,y in [('shoulder',.10,.24), ('elbow',.11,.38), ('wrist',.12,wrist),
                                 ('hip',.06,.50), ('knee',.06,knee), ('ankle',.06,.91)]:
                    points[side+'_'+name] = np.array([sign*x,y])
            return humanoid_skeleton(.30, dict(original=.20,points=points))

        a,b = pose(.68,.49),pose(.73,.55)
        self.assertAlmostEqual(a['hips'][1], 562.5)
        self.assertEqual(a['rightFoot'][:2], b['rightFoot'][:2])
        self.assertLess(a['rightLowerLeg'][1], b['rightLowerLeg'][1])
        self.assertLess(a['leftHand'][1], b['leftHand'][1])
        self.assertGreater(a['leftLowerLeg'][2], a['leftFoot'][2])
        self.assertLess(a['neck'][2], a['spine'][2])

    def test_textured_border_needs_person_segmentation_before_cropping(self):
        from petgen.sheet_proportions import _figure

        with TemporaryDirectory() as d:
            ref = Path(d)/'front.png'
            # A low-contrast wall with a brightly lit strip beside a dress.
            wall = np.linspace(100, 170, 240, dtype=np.uint8)
            image = np.broadcast_to(wall[None, :, None], (320, 240, 3)).copy()
            image[40:280, 72:168] = [50, 40, 45]
            Image.fromarray(image).save(ref)
            rgb, mask = _figure(ref, None, allow_photo=True)
            self.assertIsNone(mask)
            self.assertEqual(rgb.shape, image.shape)

    def test_raised_foot_does_not_shorten_neutral_rig(self):
        points = {'face_8': (.5, .20)}
        for side, x in [('left', .56), ('right', .44)]:
            for name, y in [('hip', .47), ('knee', .68), ('ankle', .91), ('heel', .96)]:
                points[side+'_'+name] = (x, y)
        standing = humanoid_skeleton(.28, _standing(points))
        for side in ('left', 'right'):
            lifted = {**points, side+'_ankle': (.65, .55), side+'_heel': (.67, .57)}
            self.assertEqual(humanoid_skeleton(.28, _standing(lifted)), standing)
            del lifted['left_heel'], lifted['right_heel']
            self.assertIsNone(_standing(lifted))
        self.assertIsNone(_standing({**points, 'left_ankle': (.7, .63), 'right_ankle': (.3, .60)}))

    def test_profile_retains_a_vault_socket_nose_and_forward_chin(self):
        y,x = np.indices((200,200))
        tile = np.full((200,200,4),255,np.uint8)
        tile[:,:,3] = 255*((x-99.5)**2+(y-99.5)**2<100**2)
        part = dict(id='head', crop=[0,0,200,200], placement=[350.,0.,300.,300.],
                    thickness=.30, centerDepth=-.01, skull=[500.,0.,300.,300.])
        volume = sheet_model.volume(tile,part,1000,features=[70,130,130,130,100,170,20,15,10])
        x,y,z = volume['positions'].T
        self.assertGreater(np.ptp(z), .94*np.ptp(x))
        def front(row):
            return z[(abs(y-row)<3)&(abs(x-500)<5)].max()
        self.assertGreater(front(227), front(195)+6)
        self.assertGreater(front(298), 45)

    def test_short_hair_has_its_own_rear_surface_around_both_temples(self):
        from petgen.sheet_details import describe, surface_groups

        y,x = np.indices((160, 180))
        tile = np.full((160, 180, 4), 255, np.uint8)
        tile[:, :, 3] = 255*(((x-90)/86)**2+((y-80)/78)**2 < 1.)
        atlas = np.hstack((tile, tile))
        part = dict(id='head', surface='cutout', crop=[0, 0, 180, 160], rearCrop=[180, 0, 360, 160],
                    placement=[320., 25., 360., 320.], skull=[500., 25., 345., 344.],
                    centerDepth=0., thickness=.32)
        volume = sheet_model.volume(atlas, part, 1000)
        spec = describe([part], {'head': atlas}, None, None, 1000)['head']
        groups = {key: indices for key, indices, _ in surface_groups(volume, spec, 'head', None, None)}
        self.assertEqual(set(groups), {'head', 'head.hairCap'})
        faces = volume['triangles'][groups['head.hairCap']]
        uv = volume['back_uv'][faces]
        # A longitude wrap under the jaw would stretch a whole row over one triangle.
        self.assertLess(np.ptp(uv, axis=1).max(), .2)
        pos = volume['positions'][faces].mean(axis=1)
        rim = (abs(pos[:, 1]-185) < 10) & (abs(pos[:, 2]) < 16)
        u = uv[rim, :, 0].mean(axis=1)
        self.assertLess(u[pos[rim, 0] > 500].max(), .25)
        self.assertGreater(u[pos[rim, 0] < 500].min(), .75)
        # Long hair already supplies a shared chart for the crown and hanging locks.
        self.assertNotIn('head', describe([dict(part, crown={})], {'head': atlas}, None, None, 1000))

    def test_draped_hair_shares_crown_coordinates_and_blends_towards_the_locks(self):
        # The scalp covers half the artwork. The hanging locks have their
        # own front coordinates and a different depth after draping.
        atlas = np.full((200, 100, 4), 255, np.uint8)
        crown = dict(crop=[0, 0, 100, 100], center=[500., 0.], top=0., height=200.)
        pos = np.array([[550., 145., -80.], [560., 161., -70.], [550., 175., -65.]])
        head = dict(positions=pos, back_rgba=atlas[:100], triangles=np.array([[0, 1, 2]]),
                    face_material=np.zeros(1), normals=np.array([[0., 0., -1.]]*3))
        hair = dict(head, back_rgba=atlas, front_rgba=atlas, face_material=np.zeros(1),
                    uv=np.column_stack(([.8, .84, .8], pos[:, 1]/400.)))
        sheet_model._crown_uv(head, atlas, dict(id='head', crown=crown))
        sheet_model._crown_uv(hair, atlas, dict(id='hair', crown=crown, placement=[400., 0., 200., 400.]))
        np.testing.assert_allclose(head['back_uv']*[100, 100], hair['back_uv']*[100, 200])
        self.assertTrue(np.all(hair['back_uv'][:, 0] < hair['front_uv'][:, 0]))
        self.assertTrue(np.all(hair['front_uv'][:, 0] < hair['uv'][:, 0]))
        self.assertEqual(head['face_material'][0], 1)
        self.assertEqual(hair['face_material'][0], 0)

    def test_crown_blends_only_nearby_outward_normals(self):
        pos = np.array([[10., 20., -50.], [50., 80., -20.], [60., 120., -20.]])
        head = dict(positions=pos, triangles=np.array([[0, 1, 2]]), face_material=np.ones(1),
                    normals=np.array([[0., 0., -1.]]*3))
        hair = dict(head, positions=pos.copy(), normals=np.array([[.8, 0., -.6], [0., 0., 1.], [.8, 0., -.6]]))
        hair['positions'][2, 2] -= 40.
        sheet_model.blend_crown_normals(head, hair, dict(height=200.))
        np.testing.assert_allclose(head['normals'][0], hair['normals'][0])
        np.testing.assert_allclose(head['normals'][1:], [[0., 0., -1.]]*2)
        np.testing.assert_allclose(hair['normals'][1:], [[0., 0., 1.], [.8, 0., -.6]])

    def test_matching_profile_is_measured_in_figure_units(self):
        with TemporaryDirectory() as tmp:
            views = {}
            for key, scale, width in [('front', 1, 80), ('back', 2, 80), ('side', 3, 64)]:
                mask = np.zeros((260, 160, 4), dtype=np.uint8)
                mask[20:205, 22:22+width] = 255
                mask[205:220, 50:70] = 255
                views[key] = Path(tmp)/(key+'.png')
                Image.fromarray(mask.repeat(scale, 0).repeat(scale, 1)).save(views[key])
            fit = view_sections(views, .33)
            self.assertAlmostEqual(fit['headRatio'], .8)
            self.assertAlmostEqual(fit['depth'][45], .32)
            self.assertAlmostEqual(fit['width'][45], .4)
            # The back starts above the profile, so component order differs
            # from left-to-right order on the shared reference sheet.
            pair = np.zeros((260, 300, 4), dtype=np.uint8)
            pair[:, :160] = mask
            pair[10:195, 190:270] = pair[195:210, 220:240] = 255
            both = Path(tmp)/'both.png'
            Image.fromarray(pair).save(both)
            paired = view_sections(dict(views, side=both, back=both), .33)
            self.assertAlmostEqual(paired['headRatio'], .8)
            self.assertAlmostEqual(paired['depth'][45], .32)
            self.assertAlmostEqual(paired['width'][45], .4)

    def test_adding_length_needs_hair_paint_in_both_views(self):
        with TemporaryDirectory() as tmp:
            hair, coat = (61, 148, 212), (129, 40, 16)
            colours = [None, np.array([hair]), np.array([coat])]
            views = {}
            for key, end in [('front', 110), ('back', 166), ('side', 134)]:
                mask = np.zeros((200, 120, 4), np.uint8)
                mask[:, 30:90] = [*coat, 255]
                mask[:end, 30:55] = [*hair, 255]
                views[key] = Path(tmp)/(key+'.png')
                Image.fromarray(mask).save(views[key])
            fit = view_sections(views, .33, colours=colours)
            self.assertAlmostEqual(fit['hairTip'], .67, delta=.013)  # width filter radius
            stylized = view_sections(views, .33, colours=colours, source_chin=.2)
            self.assertAlmostEqual(stylized['hairTip'], .33+.47*.67/.8, delta=.013)
            mask[:134, 30:55] = [*coat, 255]
            Image.fromarray(mask).save(views['side'])
            self.assertNotIn('hairTip', view_sections(views, .33, colours=colours))

    def test_new_sleeves_fit_the_character_without_moving_the_face_or_hands(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root/'portrait'
            look = root/'coat'
            project.create_project(original)
            project.create_project(look)
            pixels = np.zeros((320, 640, 4), np.uint8)
            for x in range(4):
                pixels[10:140, x*160+20:x*160+140] = (80, 100, 120, 255)
                pixels[170:310, x*160+55:x*160+105] = (240, 195, 160, 255)
            Image.fromarray(pixels).save(root/'parts.png')
            Image.new('RGB', (64, 64), 'blue').save(root/'portrait.png')
            src = project.import_reference(original, root/'portrait.png')
            Image.new('RGBA', (50, 100), 'ivory').save(root/'outer.png')
            outer = project.import_reference(original, root/'outer.png')
            item = project.import_reference(original, root/'parts.png', role='surface', origin='generated',
                                            references=[src['id'],outer['id']], receipt='chat-cutouts-v1')
            (original/'renders'/'one').mkdir(parents=True)
            base = sheet_model.register(original/item['path'], original/'renders'/'one'/'parts.json',
                                        outer=original/outer['path'])
            prefs = dict(body='humanoid', revision='one', sheet=item['id'], proportions=[.34, .76, .64],
                         face=[35, 76, 85, 76, 60, 99, 14, 11, 8])
            project.write_json(original/'chat.json', prefs)
            identity = wardrobe.freeze(look, wardrobe.character(original))
            rig = wardrobe.rig_template(original)
            original.rename(root/'retired')
            complete = sheet_model.register(root/'parts.png', look/'complete.json', rig=rig)
            self.assertEqual(complete['joints'], base['joints'])
            from petgen.sheet_portrait import bind
            # A larger atlas and an extra band of headwear shift pixel
            # landmarks, but must not move the eye line in model space.
            portrait = rig['portrait']
            x,y,w,h = portrait['placement']
            face = bind(dict(crop=[15, 5, 255, 330],
                             placement=[x,y-h/4,w,1.25*h]), portrait)
            # Double the sampling resolution and add 65 rows over the forehead.
            np.testing.assert_allclose((np.reshape(face[:6], (3,2))+.5-[0,65])/2,
                                       np.reshape(prefs['face'][:6], (3,2))+.5)
            np.testing.assert_allclose(face[6:], np.multiply(prefs['face'][6:], 2))
            self.assertEqual({p['id']:p['handForm'] for p in complete['parts'] if 'handForm' in p}, rig['hands'])
            # Different canvas and angled sleeves. The new hand drawings
            # mark the cuff, without dictating a new bind pose or palm.
            cloth = np.zeros((360, 520, 4), np.uint8)
            for x in (20, 290):
                cloth[10:165, x:x+180] = (120, 40, 60, 255)
            for x in (30, 155, 280, 405):
                for row in range(160):
                    start = x + row//4
                    cloth[row+184, start:start+45] = (80, 20, 30, 255)
            Image.fromarray(cloth).save(look/'coat.png')
            profile = cloth.copy()
            profile[:, 270:] = 0
            Image.fromarray(profile).save(look/'profile.png')
            result = sheet_model.register(look/'coat.png', look/'parts.json', hem=.84,
                                          identity=identity, workspace=look, profiles=look/'profile.png')
            old = {p['id']:p for p in base['parts']}
            new = {p['id']:p for p in result['parts']}
            self.assertEqual(result['joints'], base['joints'])
            self.assertEqual(new['head']['crop'], old['head']['crop'])
            self.assertNotIn('sideCrop', new['head'])
            self.assertEqual(new['outfit']['sideCrop'], [20, 10, 200, 165])
            self.assertEqual(new['hair']['placement'], old['hair']['placement'])
            self.assertTrue(Path(result['front']).is_file())
            self.assertNotEqual(new['head']['png'], new['outfit']['png'])
            for name in ('head', 'hair'):
                self.assertEqual(project.sha256(Path(new[name]['outerPng'])), outer['sha256'])
            for side in ('left', 'right'):
                self.assertEqual(new[side+'Palm']['handForm'], old[side+'Palm']['handForm'])
                self.assertLess(new[side+'Arm']['wristShift'], -5.)

    def test_blink_retires_the_separate_lid_fold_but_keeps_brow_and_fringe(self):
        for skin in ((246,211,185),(184,115,81)):
            with self.subTest(skin=skin):
                head = np.full((144,224,4),(*skin,255),np.uint8)
                y,x = np.indices(head.shape[:2])
                head[12:82,108:116,:3] = [84,75,128]
                for cx in (70,154):
                    offset = (x-cx)/28.
                    eye = offset**2+((y-74)/19.)**2<1.
                    head[eye,:3] = (44,25,44)
                    # A bright lower reflection separates the last line of ink.
                    head[93:97,cx-6:cx+7,:3] = (255,251,249)
                    head[97:99,cx-6:cx+7,:3] = (56,30,33)
                    head[33:37,cx-17:cx+17,:3] = (36,28,51)
                    # A separate blush patch below the outer lashes should
                    # never be stretched across the closed eyelid.
                    outer = cx-33 if cx<112 else cx+33
                    head[89:103,outer-7:outer+8,:3] = (227,44,106)
                    fold = (abs(y-(50+9.*offset**2))<1.3) & (abs(offset)<.73)
                    head[fold,:3] = np.array(skin)-55
                field = eyelids(head,[70,74,154,74,112,115,28,22,14])[:,:224]
                for cx in (70,154):
                    self.assertGreater(field[50,cx,3],230)
                    self.assertGreater(field[74,cx,3],230)
                    self.assertGreater(field[98,cx,3],230)
                    np.testing.assert_allclose(field[50,cx,:3],skin,atol=5)
                    at = cx-28 if cx<112 else cx+28
                    np.testing.assert_allclose(field[74,at,:3],skin,atol=6)
                    self.assertEqual(field[35,cx,3],0)
                self.assertEqual(field[66,112,3],0)

    def test_short_hair_stays_on_the_head_and_long_hair_uses_visible_length(self):
        head = np.ones((100, 95), bool)
        self.assertEqual(_hair(.33, [head, head], None), .33)
        # Matching red clothing can touch a flared bob in the colour mask.
        y, x = np.ogrid[:100, :140]
        bob = np.abs(x-70) < 20+.48*y
        self.assertEqual(_hair(.33, [bob, bob], .65), .33)
        long = np.ones((180, 90), bool)
        self.assertAlmostEqual(_hair(.33, [head, long], None), .627)

        # An isolated accessory below the tips has the same colour as the hair.
        hair, outfit = (40, 132, 64), (250, 125, 80)
        pixels = np.full((400, 200, 3), outfit, np.uint8)
        pixels[:220, 30:60] = pixels[:220, 140:170] = hair
        pixels[300:370, 80:120] = hair
        colours = [None, np.array([hair]), np.array([outfit])]
        solid = np.ones(pixels.shape[:2], bool)
        end = _visible_tip(pixels, solid, .25, colours)
        self.assertAlmostEqual(_hair(.33, [head, long], end), .55, delta=.02)
        pixels[140:144] = outfit
        self.assertAlmostEqual(_visible_tip(pixels, solid, .25, colours), .55, delta=.02)
        self.assertIsNone(_visible_tip(pixels, solid, .25, [None, colours[1], colours[1]]))

    def test_round_shoulder_uses_visible_arms_instead_of_the_widening_head(self):
        y, x = np.ogrid[:200, :200]
        torso = ((y-84)/84)**2 + ((x-100)/74)**2 <= 1
        legs = (y >= 150) & (np.abs(np.abs(x-100)-32) < 19)
        arm = np.ones((54, 30), bool)
        leg = np.ones((50, 38), bool)
        parts = [torso[:169], torso[:169], arm, arm, leg, leg]
        for top in (65, 89):
            arms = (y >= top) & (y < top+54) & (np.abs(np.abs(x-100)-77) < 15)
            shoulder, base, reach = _compact(torso | arms | legs, parts)
            self.assertAlmostEqual(shoulder, (top+.125*54)/200, delta=.035)
            self.assertAlmostEqual(base, .84, delta=.015)
            self.assertAlmostEqual(reach, .875*54/200, delta=.02)

    def test_compact_taper_is_not_a_gap_between_legs(self):
        body = np.ones((200, 160), bool)
        body[105:155, :60] = body[105:155, 100:] = False
        limbs = [np.ones((80, 24), bool)]*4
        pieces = [body[:155], body[:155], *limbs]
        self.assertIsNone(_compact(body, pieces))
        body[155:, 72:88] = False
        self.assertAlmostEqual(_compact(body, pieces)[1], .775)

    def test_bent_leg_gap_ends_at_a_ground_shadow(self):
        y, x = np.ogrid[:300, :210]
        solid = np.ones((300, 210), bool)
        for offset in (-1, 1):
            centre = 105 + offset*(y-220)*.6
            shape = solid & ~((y >= 220) & (y < 282) & (abs(x-centre) < 12))
            self.assertAlmostEqual(_compact_base(shape), 220/300)
        shape[264:] = True
        self.assertIsNone(_compact_base(shape))

    def test_fine_smile_beats_shading_below_the_lip(self):
        from petgen.face_landmarks import _compact_face
        y, x = np.ogrid[:300, :220]
        gray = np.full((300, 220), 240, np.uint8)
        gray[(abs(x-110)-36)**2 + (y-60)**2 < 12**2] = 12
        gray[82:86, 86:135] = 45
        gray[(x-110)**2+(y-100)**2 < 9**2] = 149
        face = _compact_face(gray, np.ones_like(gray, bool))
        self.assertLess(abs(face[5]-84), 2)

    def test_touching_boot_seam_reaches_the_soles(self):
        y, x = np.ogrid[:300, :220]
        solid = (y < 243) | (abs(x-110) < 60)
        pixels = np.full((300, 220, 3), (253, 184, 58), np.uint8)
        pixels[206:269, 108:113] = (42, 17, 32)
        self.assertIsNone(_compact_base(solid, pixels))
        pixels[206:243] = (10, 80, 91)
        pixels[269:, 108:113] = (42, 17, 32)
        pixels[266:269] = (42, 17, 32)
        self.assertAlmostEqual(_compact_base(solid, pixels), .81, delta=.01)

    def test_narrow_legs_above_touching_shoes(self):
        y, x = np.ogrid[:400, :220]
        solid = (y < 315) | (abs(x-110) <= 13) | (y >= 362)
        pixels = np.full((400, 220, 3), (55, 159, 215), np.uint8)
        pixels[315:, 106:115] = 0
        pixels[362:370] = 0
        self.assertAlmostEqual(_compact_base(solid, pixels), 315/400)
        pixels[:315, 106:115] = 0
        self.assertIsNone(_compact_base(solid, pixels))

    def test_floor_gap_ignores_an_armhole_and_a_round_backdrop(self):
        from petgen.chat import run

        y, x = np.ogrid[:240, :200]
        feet = (y >= 180) & (np.abs(np.abs(x-100)-37) < 24)
        torso = (y < 202) & (abs(x-100) <= 79)
        torso[123:165, 88:117] = False
        self.assertIsNone(_compact_base(torso | (y >= 180)))
        self.assertIsNone(_compact_base(feet | ((x-100)**2+(y-104)**2 < 99**2)))
        with TemporaryDirectory() as temp:
            file = Path(temp)/'front.png'
            Image.fromarray(np.where(feet | torso, 0, 255).astype('uint8')).save(file)
            result = run(file, body='compact')
            self.assertEqual(result['required'], ['back', 'video'])
            self.assertAlmostEqual(result['bodyFit']['measuredBase'], 202/240)
            self.assertTrue(result['bodyFit']['provisionalArms'])
            self.assertEqual(len(result['skeleton']['joints']['spine']), 3)
            self.assertEqual(list(file.parent.iterdir()), [file])

    def test_standing_crop_excludes_the_stand_and_requires_both_feet(self):
        points = {'face_8': [90, 220]}
        for side, x in [('left_', 68), ('right_', 116)]:
            for joint, y in zip(('eye','shoulder','hip','knee','ankle','heel'), (170,240,440,590,730,750)):
                points[side+joint] = [x, y]
        self.assertEqual(_inset_bounds(points, 1000), (95, 760))
        points['left_knee'][1] = 740
        self.assertIsNone(_inset_bounds(points, 1000))
        points['left_knee'][1] = 590
        del points['right_heel']
        self.assertIsNone(_inset_bounds(points, 1000))

    def test_faint_irises_and_lip_outscore_dark_marks_in_the_fringe(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'face.png'
            head = np.full((216, 224, 4), (248, 216, 186, 255), np.uint8)
            y, x = np.ogrid[:216, :224]
            for cx in (72, 152):
                head[((x-cx)/14)**2+((y-141)/16)**2 < 1, :3] = 116
            for cx in (90, 134):
                head[89:106, cx-7:cx+8, :3] = 12
            head[178:181, 100:125, :3] = 55
            Image.fromarray(head).save(path)
            recipe = dict(front=path, parts=[dict(id='head', crop=[0, 0, 224, 216])])
            face = locate(recipe, False)
            np.testing.assert_allclose(face[:6], [72, 141, 152, 141, 112, 179], atol=8)

    def test_face_is_local_to_the_registered_surface_and_requires_a_lip(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'sheet.png'
            for name, height, y in [('head', 240, 152), ('body', 480, 54), ('body', 480, 232)]:
                with self.subTest(surface=name, y=y):
                    crop = [64, 20, 304, height+20]
                    recipe = dict(front=path, parts=[dict(id=name, crop=crop)])
                    sheet = np.zeros((height+50, 384, 4), dtype=np.uint8)
                    patch = sheet[20:height+20, 64:304]
                    patch[:] = (240, 212, 174, 255)
                    v, u = np.ogrid[:height, :240]
                    for x in (84, 156):
                        patch[(u-x)**2+(v-y)**2 < 14**2, :3] = 35
                    Image.fromarray(sheet).save(path)
                    self.assertIsNone(locate(recipe, name == 'body'))
                    patch[y+35:y+38, 108:132, :3] = 40
                    Image.fromarray(sheet).save(path)
                    face = locate(recipe, name == 'body')
                    np.testing.assert_allclose(face[:6], [84, y, 156, y, 120, y+36], atol=7)
                    self.assertAlmostEqual(face[8], 12, delta=3)

    def test_new_dance_matches_only_one_consistent_character_design(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name, colour in [('source', 'white'), ('parts', 'green'), ('face', 'blue'), ('side', 'red')]:
                Image.new('RGB', (32, 32), colour).save(base/(name+'.png'))
            digest = project.sha256(base/'source.png')

            def completed(suffix, shape, review=False, side=False, angle=None):
                root = base/(digest[:16]+'-'+suffix)
                project.create_project(root)
                src = project.import_reference(root, base/'source.png')
                views = {angle: project.import_reference(root, base/'side.png')['id']} if angle else {}
                sheet = project.import_reference(root, base/'parts.png', role='surface', origin='generated',
                                                 references=[src['id'], *views.values()], receipt='chat-cutouts-v1')
                paint = project.import_reference(root, base/'face.png', role='surface', origin='generated',
                                                 references=[sheet['id']], receipt='chat-expressions-v1')
                prefs = dict(sheet=sheet['id'], paint=paint['id'], body='compact',
                             proportions=shape, face=None, revision='one', actor='previous-video')
                if angle:
                    prefs['sourceViews'] = views
                if side:
                    parent = sheet if side == 'matched' else src
                    profile = project.import_reference(root, base/'side.png', role='surface', origin='generated',
                                                       references=[parent['id']], receipt='chat-profiles-v1')
                    prefs.update(body='humanoid', profiles=profile['id'])
                project.write_json(root/'chat.json', prefs)
                project.write_json(root/'renders/one/render.json', dict(checks=dict(needsReview=review)))

            original = [.3, .72, .4]
            completed('first', original)
            completed('repeat', original)
            completed('flagged', [.32, .8, .5], review=True)
            design, _, parts, paint, profiles = _previous_artwork(base, digest, None)
            self.assertIsNone(profiles)
            self.assertEqual(design['proportions'], original)
            self.assertEqual(design['body'], 'compact')
            self.assertEqual(project.sha256(parts), project.sha256(base/'parts.png'))
            self.assertEqual(project.sha256(paint), project.sha256(base/'face.png'))
            self.assertIsNone(_previous_artwork(base, digest, 'humanoid'))
            self.assertIsNone(_previous_artwork(base, digest[:16]+'0'*48, None))
            # An occluded dancer in a previous clip cannot invalidate clean artwork.
            source_only = base/(digest[:16]+'-flagged')/'renders/one/render.json'
            project.write_json(source_only, dict(checks=dict(needsReview=True, renderNeedsReview=False,
                               sourceReview=dict(heldFrames=1))))
            self.assertIsNone(_previous_artwork(base, digest, 'compact'))
            project.write_json(source_only, dict(checks=dict(needsReview=True, renderNeedsReview=True)))
            self.assertIsNotNone(_previous_artwork(base, digest, 'compact'))
            completed('different', [.31, .72, .42])
            self.assertIsNone(_previous_artwork(base, digest, 'compact'))
            completed('unrelated', original, side='other')
            self.assertIsNone(_previous_artwork(base, digest, 'humanoid'))
            completed('new', original, side='matched')
            design, _, _, _, profiles = _previous_artwork(base, digest, 'humanoid')
            self.assertEqual(design['profiles'], project.sha256(base/'side.png'))
            self.assertEqual(project.sha256(profiles), design['profiles'])
            completed('more-views', original, side='matched', angle='back')
            extra = project.sha256(base/'side.png')
            self.assertIsNone(_previous_artwork(base, digest, 'humanoid', {'side': extra}))
            prior = _previous_artwork(base, digest, 'humanoid', {'back': extra})
            self.assertEqual(prior[1].name, digest[:16]+'-more-views')
