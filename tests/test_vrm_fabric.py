from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/yourpet/scripts'))
from petgen.image_fabric import build_fabric, sleeve_clearance
from petgen.sheet_model import register, volume


def test_different_size_profile_sheet_preserves_rig_and_registers_both_legs(tmp_path):
    import json
    from PIL import Image

    sheet = np.zeros((200, 400, 4), np.uint8)
    for x in (50, 150, 250, 350):
        sheet[5:95, x-20:x+20] = (215, 145, 75, 255)
        sheet[110:190, x-7:x+7] = (80, 70, 100, 255)
    side = np.zeros((300, 180, 4), np.uint8)
    for x in (45, 135):
        side[5:140, x-25:x+25] = (70, 80, 90, 255)
        side[155:290, x-10:x+10] = (40, 50, 60, 255)
    image, profiles, output = tmp_path/'sheet.png', tmp_path/'side.png', tmp_path/'model.json'
    Image.fromarray(sheet).save(image)
    Image.fromarray(side).save(profiles)
    register(image, output)
    rest = json.loads(output.read_bytes())['joints']
    register(image, output, profiles=profiles)
    recipe = json.loads(output.read_bytes())
    assert recipe['joints'] == rest
    parts = {p['id']: p for p in recipe['parts']}
    for name in ('leftLeg', 'rightLeg'):
        assert parts[name]['sideCrop'] == [125, 155, 145, 290]
        assert Path(parts[name]['sidePng']) == profiles
    assert 'sidePng' not in parts['hair']


def test_swept_dress_keeps_the_hem_open_and_joins_the_side_paint():
    atlas = np.zeros((160, 200, 4), np.uint8)
    for y in range(160):
        radius = 24 + y//7
        atlas[y, 50-radius:50+radius] = (210, 30, 50, 255)
        atlas[y, 150-radius:150+radius] = (40, 20, 195, 255)
    side = np.full((185, 90, 4), (25, 175, 30, 255), np.uint8)
    part = dict(id='outfit', crop=[0, 0, 100, 160], rearCrop=[100, 0, 200, 160],
                placement=[400, 300, 200, 450], centerDepth=0., thickness=.18,
                depthProfile=[[0, 0, 1], [1, 0, 1.4]], fitSections=True)
    mesh = volume(atlas, part, 1000, side_atlas=side)
    x, y, z = mesh['positions'].T
    hem = y > 745
    assert np.ptp(x[hem]) > np.ptp(x[y < 310])
    assert np.hypot(x-500, z)[hem].min() > .9 * np.ptp(z[hem]) / 2
    assert not (y[mesh['triangles']] == y.max()).all(axis=1).any()
    assert mesh['double_sided'] and np.isfinite(mesh['normals']).all()
    # The inward side is a continuous return, with its own unprinted
    # material and an open boundary above the hem.
    inside = mesh['triangles'][mesh['hem_return']]
    assert np.ptp(y[inside]) > .35 * np.ptp(y)
    assert np.ptp(mesh['lining_rgba'][:, :, 0]) > 0
    normal = mesh['normals']
    inner = np.unique(inside)
    inward = normal[inner,0]*(x[inner]-500) + normal[inner,2]*z[inner]
    assert np.mean(inward < 0) > .94
    front, back = mesh['front_rgba'], mesh['back_rgba']
    np.testing.assert_array_equal(front[:, [0, -1]], back[:, [-1, 0]])
    np.testing.assert_array_equal(front[90, 0], side[90, 45])
    np.testing.assert_array_equal(front[90, front.shape[1]//2], atlas[80, 50])
    np.testing.assert_array_equal(back[90, back.shape[1]//2], atlas[80, 150])


def test_front_panel_uses_each_sleeves_flare_and_excludes_the_hand():
    rest = {'chest': np.array([10., 0., 0.])}
    parts = [{'bones': ['chest']}]
    regions = [{'positions': np.array([[7., 0., 4.], [12., 0., 0.]])}]
    for side, width in [('left', 2.), ('right', 1.)]:
        lower, wrist = side+'LowerArm', side+'Hand'
        rest[lower], rest[wrist] = np.zeros(3), np.array([0., 10., 0.])
        parts.extend([{'bones': [side+'UpperArm', lower]}, {'bones': [lower, wrist]}])
        regions.extend([{'positions': np.array([[width, 2., 0.], [.25, 10., 0.]])},
                        {'positions': np.array([[4., 10., 0.]])}])
    assert sleeve_clearance(parts, regions, rest, .01) is None
    parts[0]['sleeveClearance'] = True
    fit = sleeve_clearance(parts, regions, rest, .01)
    assert fit['radius'] == pytest.approx(.05)
    assert not fit.get('torsoContour')
    left, right = fit['arms']
    assert max(left) == pytest.approx(.025)
    assert max(right) == pytest.approx(.015)
    assert left[-1] == right[-1] == pytest.approx(.0075)


def test_sheet_clearance_uses_chest_depth_and_ignores_tail_and_hem():
    rest = {'chest': np.array([0., 0., 0.])}
    parts = [{'surface': 'cutout', 'bones': ['chest'], 'sleeveClearance': True}]
    regions = [{'positions': np.array([[0., 1., 4.], [11., 1., -2.], [0., 9., 8.]])}]
    for side, x in [('left', 3.), ('right', -3.)]:
        bones = [side+name for name in ('UpperArm', 'LowerArm', 'Hand')]
        for name, y in zip(bones, [-1., 2., 5.]):
            rest[name] = np.array([x, y, 0.])
        parts.append({'surface': 'cutout', 'bones': bones})
        regions.append({'positions': np.array([[x, 2., 1.], [x, 5., .6]])})
    fit = sleeve_clearance(parts, regions, rest, .1)
    assert fit['radius'] == pytest.approx(.4)
    assert fit['torsoContour']
    assert fit['arms'][0] == fit['arms'][1]


def test_flared_skirt_leaves_room_for_hanging_arms_but_a_side_attachment_does_not(tmp_path):
    import json
    from PIL import Image

    sheet = np.zeros((200, 400, 4), dtype=np.uint8)
    for x in (50, 150, 250, 350):
        sheet[5:95, x-12:x+12, 3] = 255
        sheet[110:190, x-6:x+6, 3] = 255

    def arm():
        image, output = tmp_path/'sheet.png', tmp_path/'parts.json'
        Image.fromarray(sheet).save(image)
        register(image, output)
        recipe = json.loads(output.read_bytes())
        points = [recipe['joints']['left'+bone] for bone in ('UpperArm', 'LowerArm', 'Hand')]
        part = next(p for p in recipe['parts'] if p['id']=='leftArm')
        assert part['centerDepth'] == pytest.approx(points[0][2]/1000)
        return np.asarray(points)

    straight = arm()
    sheet[50:92, 250:292, 3] = 255
    np.testing.assert_allclose(arm(), straight)
    sheet[50:92, 208:250, 3] = 255
    flared = arm()
    assert flared[0, 2] > straight[0, 2]
    np.testing.assert_allclose(np.diff(flared, axis=0), np.diff(straight, axis=0))


def test_a_flare_above_the_cuff_yields_to_the_forearm_without_changing_the_outline():
    # The sleeve ends at y=600. A single measurement there misses the cape.
    cloth = np.zeros((200, 200, 4), dtype=np.uint8)
    cloth[:, 50:150, 3] = 255
    cloth[80:135, 10:190, 3] = 255
    panel = dict(id='outfit', crop=[0, 0, 200, 200], placement=[300, 300, 400, 400],
                 centerDepth=0, thickness=.19, sleeveClearance=True)
    joints = {}
    for side, sign in [('left', 1), ('right', -1)]:
        joints[side+'UpperArm'] = np.array([500+sign*100, 340, 20])
        joints[side+'Hand'] = np.array([500+sign*100, 600, 20])
    original = volume(cloth, panel, 1000)['positions']
    fitted = volume(cloth, panel, 1000, joints)['positions']
    np.testing.assert_array_equal(original[:, :2], fitted[:, :2])
    x, y, z = original.T
    delta = z - fitted[:, 2]
    for sign in (1, -1):
        edge = (sign*(x-500) > 158) & (y > 510) & (y < 545)
        assert delta[edge].min() > 0
    # The centre of the bodice and the skirt below the wrist stay fixed.
    np.testing.assert_array_equal(delta[(abs(x-500)<50) | (y>610)], 0)


def test_cutout_rim_keeps_sleeve_colours_separate_and_ignores_finger_gaps():
    atlas = np.zeros((120, 80, 4), dtype=np.uint8)
    atlas[:, :40] = (200, 50, 30, 255)
    atlas[:, 40:] = (30, 50, 200, 255)
    atlas[:, [0, -1], :3] = 0
    atlas[92:, 38:42] = 0
    part = dict(id='leftArm', crop=[0, 0, 80, 120], placement=[0, 0, 80, 120],
                centerDepth=0, thickness=.07)
    surface = volume(atlas, part, 1000)
    rim = surface['triangles'][surface['face_material'] == 2]
    assert len(rim) and surface['positions'][rim, 1].max() < 94
    centres = surface['positions'][rim].mean(axis=1)
    u, v = surface['side_uv'][rim].mean(axis=1).T
    paint = surface['side_rgba']
    rgb = paint[(v*len(paint)).astype(int), (u*paint.shape[1]).astype(int)]
    assert rgb[centres[:, 0] < 40, 0].min() > 160
    assert rgb[centres[:, 0] > 40, 2].min() > 160


def test_thin_hair_keeps_its_tip_without_extruding_a_wide_ribbon():
    tile = np.zeros((180, 150, 4), dtype=np.uint8)
    tile[50:170, 15:135] = (28, 58, 130, 255)
    tile[4:55, 60:68] = (67, 86, 180, 255)
    tile[9:22, 100:113] = (255, 0, 0, 255)
    part = dict(id='hair', crop=[0, 0, 150, 180], placement=[0, 0, 150, 180],
                centerDepth=0., thickness=.12)
    mesh = volume(tile, part, 1000)
    x, y, z = mesh['positions'].T
    assert y.min() < 6 and x[y < 25].max() < 70
    assert 0 < np.ptp(z[y < 25]) < .2*np.ptp(z)
    assert len(mesh['face_material']) == len(mesh['triangles'])


def test_head_side_uses_back_paint_without_moving_the_front_face():
    sheet = np.full((120, 200, 4), 255, dtype=np.uint8)
    part = dict(id='head', crop=[0, 0, 100, 120], placement=[0, 0, 100, 120],
                rearCrop=[100, 0, 200, 120], centerDepth=0, thickness=.1)
    head = volume(sheet, part, 1000)
    x, y, z = head['positions'][head['triangles']].mean(axis=1).T
    temple = (x < 4) & (abs(y-60) < 12) & (z > 0) & (z < 12)
    face = (abs(x-50) < 20) & (abs(y-60) < 25) & (z > 0)
    assert temple.any() and np.all(head['face_material'][temple] == 1)
    assert face.any() and np.all(head['face_material'][face] == 0)


def test_side_of_each_lock_stays_on_its_own_paint_below_the_crown(tmp_path):
    from PIL import Image

    sheet = np.zeros((400, 800, 4), dtype=np.uint8)
    for x in (100, 500, 700):
        sheet[4:150, x-65:x+65] = 255
    for x in (100, 300, 500, 700):
        sheet[216:390, x-21:x+21] = 255
    sheet[4:196, 248:352] = 255
    path = tmp_path/'locks.png'

    def fit():
        Image.fromarray(sheet).save(path)
        recipe = register(path, tmp_path/'parts.json', hair=.60)
        return {p['id']: p for p in recipe['parts']}

    sheet[84:89, 270:330] = 0
    intact = fit()
    assert intact['head']['rearCrop'][3] > 89 and 'nape' not in intact['hair']

    sheet[84:196, 270:330] = 0
    sheet[84:196, 248:270] = (230, 30, 20, 255)
    sheet[84:196, 330:352] = (30, 20, 230, 255)
    parts = fit()
    assert parts['head']['rearCrop'][3] == 84
    hair = volume(sheet, parts['hair'], 1000)
    sides = hair['triangles'][hair['face_material'] == 2]
    tips = sides[hair['positions'][sides, 1].min(axis=1) > 400]
    x = hair['positions'][tips, 0].mean(axis=1)
    assert (x < 500).any() and (x > 500).any()
    pixels = hair['side_rgba']
    u, v = (hair['side_uv'][tips] * pixels.shape[1::-1]).astype(int).transpose(2, 0, 1)
    assert np.all(pixels[v[x < 500], u[x < 500]] == (230, 30, 20, 255))
    assert np.all(pixels[v[x > 500], u[x > 500]] == (30, 20, 230, 255))


def test_protruding_detail_keeps_its_paint_when_the_back_has_only_cloth():
    atlas = np.zeros((110, 170, 4), dtype=np.uint8)
    atlas[:, :60] = (50, 60, 70, 255)
    atlas[45:65, 60:110] = (10, 50, 200, 255)
    atlas[:, 110:] = 255
    panel = dict(id='outfit', crop=[0, 0, 110, 110], rearCrop=[110, 0, 170, 110],
                 placement=[470, 300, 110, 110], centerDepth=0, thickness=.06)
    cloth = volume(atlas, panel, 1000)
    x, _, z = cloth['positions'][cloth['triangles']].mean(axis=1).T
    tip = x > 560
    back = (abs(x-500) < 10) & (z < 0)
    assert tip.any() and np.all(cloth['face_material'][tip] == 0)
    assert back.any() and np.all(cloth['face_material'][back] == 1)


def test_garment_and_lining_keep_independent_texels_after_packing():
    grid = [[[0, 0, 1], [1, 0, 0]], [[0, 1, 1], [1, 1, 0]]]
    atlas = np.arange(21 * 15 * 4, dtype=np.uint16).reshape(15, 21, 4)
    front = [[[2, 1], [6, 2]], [[1, 4], [5, 4]]]
    lining = [[[20, 14], [17, 14]], [[20, 11], [17, 10]]]
    cloth = build_fabric(grid, [0, 0, 1], atlas, atlas, None, fabric_pixels=front, lining_pixels=lining)
    for uv, label, pixels in zip(np.split(cloth['uv'], 2), ('front', 'back'), (front, lining)):
        image = cloth[label + '_rgba']
        assert image.size < atlas.size
        x, y = np.rint(uv * image.shape[1::-1] - .5).astype(int).T
        u, v = np.array(pixels).reshape(-1, 2).T
        np.testing.assert_array_equal(image[y, x], atlas[v, u])
    with pytest.raises(ValueError, match='outside'):
        build_fabric(grid, [0, 0, 1], atlas, atlas, None, lining_pixels=np.array(lining) + 1)


def test_outer_panels_expose_cuffs_without_opening_the_seam():
    grid = np.array([[[x, y, 0] for x in range(0, 101, 5)] for y in range(0, 81, 10)])
    joints = {side+name: np.array([x, y, 0]) for side, x in [('left', 75), ('right', 25)]
              for name, y in [('LowerArm', 60), ('Hand', 80)]}

    def open_panel(panel):
        cloth = build_fabric(panel, [0, 0, 1], None, None, None, cuff_reveal=.5, joints=joints)
        return np.split(cloth['positions'], 2)[0].reshape(panel.shape)

    first, second = open_panel(grid[:, :7]), open_panel(grid[:, 6:])
    np.testing.assert_array_equal(first[:, -1], second[:, 0])
    assert first[-1, 5, 1] == second[-1, 9, 1] == 70
    assert second[-1, 4, 1] == 80
    assert np.all(np.diff(second[:, :, 1], axis=0) > 0)
    np.testing.assert_array_equal(first[0], grid[0, :7])
    with pytest.raises(ValueError, match='cuffReveal'):
        open_panel(grid[::-1])
