import json
from collections import Counter
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'skills/yourpet/scripts'))
from petgen.image_hand import build_hand, bind_fingers, finger_joints
from petgen.vrm_gestures import DETAILS, EXPRESSIONS, PRESETS, _expression, apply_gestures
from petgen.vrm_reference_motion import _write_vrma


class GestureTest(unittest.TestCase):
    def test_face_bearing_follows_nose_offset_without_turning_the_back_of_the_head(self):
        names = ['hips', 'head', 'leftLowerArm', 'leftHand', 'rightLowerArm', 'rightHand']
        rig = dict(joint_names=names, joint_parents=np.array([-1,0,0,2,0,4]),
                   joint_offsets=np.zeros((len(names),3)))
        points = [dict(name=name, x=x, y=30, score=.95)
                  for name, x in [('left_ear', 60), ('right_ear', 30), ('nose', 58)]]
        rows = [dict(ptsMs=i*40, observations=[dict(joints=points)]) for i in range(10)]
        poses = np.tile(np.eye(3), (len(rows), len(names), 1, 1))
        rear = np.diag([-1., 1., -1.])
        poses[5:, 1] = rear
        apply_gestures(rows, poses, rig, .45, Counter())
        self.assertGreater(poses[0, 1, 0, 2], .3)
        np.testing.assert_allclose(poses[5, 1], rear, atol=1e-8)

    def test_eye_line_does_not_roll_the_head_over_during_a_turn(self):
        from scipy.spatial.transform import Rotation
        names = ['hips', 'head', 'leftLowerArm', 'leftHand', 'rightLowerArm', 'rightHand']
        rig = dict(joint_names=names, joint_parents=np.array([-1,0,0,2,0,4]),
                   joint_offsets=np.zeros((len(names),3)))
        # The detector reports eyes in frontal order even as the back of
        # the head faces the camera, then loses them for one exposure.
        eyes = [dict(name='left_eye', x=36, y=24, score=.95),
                dict(name='right_eye', x=16, y=20, score=.95)]
        yaw = [0, 0, 0, 40, 80, 130, 175, -175, -120, -60, 0, 0, 0]
        rows = [dict(ptsMs=i*40, observations=[dict(joints=[] if i==7 else eyes)]) for i in range(len(yaw))]
        poses = np.tile(np.eye(3), (len(rows), len(names), 1, 1))
        poses[:, 1] = Rotation.from_euler('y', yaw, degrees=True).as_matrix()
        before = poses[:, 1].copy()
        counts = Counter()
        apply_gestures(rows, poses, rig, .45, counts)
        np.testing.assert_allclose(poses[5:9, 1], before[5:9], atol=1e-8)
        self.assertGreater(poses[0, 1, 1, 0], .15)
        self.assertGreater(poses[-1, 1, 1, 0], .15)
        self.assertEqual(counts['eyeLine'], 9)

    def test_smoothing_keeps_clear_blink_contact_without_forcing_blur_or_downward_gaze(self):
        names = ['hips', 'head', 'leftLowerArm', 'leftHand', 'rightLowerArm', 'rightHand']
        rig = dict(joint_names=names, joint_parents=np.array([-1,0,0,2,0,4]),
                   joint_offsets=np.zeros((len(names),3)))
        face = dict.fromkeys(DETAILS, 0.)
        for side in ('Left', 'Right'):
            face.update({'eyeLook'+key+side: 0. for key in ('Up', 'Down', 'In', 'Out')})
        face.update(eyeBlinkLeft=0., eyeBlinkRight=0., apertureLeft=.33, apertureRight=.33,
                    lipGap=0., jawOpen=0., eyeDetail=.22)
        closed = dict(face, apertureLeft=.06, apertureRight=.09, eyeBlinkLeft=.61, eyeBlinkRight=.58)
        faces = [face, closed, face, dict(closed, eyeDetail=.12), face,
                 dict(closed, apertureRight=.19, eyeLookDownRight=.77), face]
        rows = [dict(ptsMs=i*33, observations=[dict(joints=[])], details=dict(face=f))
                for i,f in enumerate(faces)]
        poses = np.tile(np.eye(3), (len(rows),len(names),1,1))
        lids = apply_gestures(rows, poses, rig, .45, Counter())[:, :2]
        np.testing.assert_array_equal(lids[1], [1., 1.])
        self.assertLess(lids[3].max(), .5)
        self.assertLess(lids[5].max(), .95)
        self.assertGreater(lids[2].min(), 0.)

    def test_fingerless_reach_raises_the_socket_without_rotating_the_arm_in_world_space(self):
        names = ['hips','head','leftShoulder','leftUpperArm','leftLowerArm','leftHand',
                 'rightUpperArm','rightLowerArm','rightHand']
        offsets = np.array([[0,0,0],[0,-.3,0],[.09,.07,.04],[.16,-.07,.08],[.18,0,0],
                            [.17,0,0],[-.2,0,0],[-.18,0,0],[-.17,0,0]])
        rig = dict(joint_names=names, joint_parents=np.array([-1,0,0,2,3,4,0,6,7]), joint_offsets=offsets)
        joints = [dict(name=k, x=10, y=y, score=.95) for k,y in
                  [('left_eye',60), ('right_eye',60), ('left_shoulder',120), ('left_wrist',43)]]
        rows = [dict(ptsMs=i*40, observations=[dict(joints=joints)]) for i in range(6)]
        poses = np.tile(np.eye(3), (len(rows),len(names),1,1))
        apply_gestures(rows, poses, rig, .45, Counter())
        shoulder, upper = poses[0,2:4]
        self.assertLess((shoulder @ offsets[3])[1],offsets[3,1])
        np.testing.assert_allclose(shoulder @ upper, np.eye(3), atol=1e-7)
        np.testing.assert_allclose(poses[0,4:],np.tile(np.eye(3),(5,1,1)))

    def test_high_wrist_with_hidden_knuckles_scales_with_the_rig(self):
        names = ['hips','head','leftShoulder','leftUpperArm','leftLowerArm','leftHand',
                 'leftMiddleProximal','rightUpperArm','rightLowerArm','rightHand']
        offsets = np.array([[0,0,0],[0,-.13,0],[.03,0,0],[.06,0,0],[.135,0,0],
                            [.14,0,0],[.04,0,0],[-.09,0,0],[-.135,0,0],[-.14,0,0]])
        points = [dict(name=k, x=x, y=y, score=.95) for k,x,y in
                  [('left_eye',105,60),('right_eye',65,60),('left_shoulder',135,120),('left_wrist',145,45)]]
        rows = [dict(ptsMs=i*40, observations=[dict(joints=points)]) for i in range(6)]
        results = []
        for scale in (.5, 1.8):
            rig = dict(joint_names=names, joint_parents=np.array([-1,0,0,2,3,4,5,0,7,8]),
                       joint_offsets=scale*offsets, face_plane=(np.zeros(3),scale*.1,scale*.06))
            poses = np.tile(np.eye(3), (len(rows),len(names),1,1))
            apply_gestures(rows, poses, rig, .45, Counter())
            wrist = scale*offsets[2]
            frame = np.eye(3)
            for k in (2,3,4):
                frame = frame @ poses[0,k]
                wrist += frame @ rig['joint_offsets'][k+1]
            self.assertLess(wrist[1],scale*offsets[1,1])
            np.testing.assert_allclose(frame @ poses[0,5],np.eye(3),atol=1e-7)
            np.testing.assert_allclose(poses[0,7:],np.tile(np.eye(3),(3,1,1)))
            results.append(wrist/scale)
        np.testing.assert_allclose(*results,atol=1e-7)

    def test_rotating_hand_keeps_opposite_paint_and_articulated_fingertips(self):
        rest = {'rightHand': np.array([0., 0., 0.])}
        form = dict(wrist='rightHand', tip=[0., 75., 0.], palmWidth=48., thumbSide=1,
                    skin=[215, 158, 106], articulated=True)
        joints = list(finger_joints(form, rest))
        keys = [*rest]+[name for name, _, _ in joints]
        self.assertEqual(len(set(keys)), 16)
        mesh = build_hand(form, rest, None)
        self.assertFalse(np.array_equal(mesh['front_rgba'], mesh['back_rgba']))
        ids = np.zeros((len(mesh['digits']), 4), dtype=int)
        weights = np.zeros_like(ids, dtype=float)
        bind_fingers(mesh['digits'], form, keys, ids, weights)
        np.testing.assert_allclose(weights.sum(axis=1), 1.)
        self.assertEqual(set(ids[weights > .5]), set(range(len(keys))))

    def test_single_eye_action_and_palm_rotation_without_visible_legs(self):
        names = ['hips','head','leftLowerArm','leftHand','rightLowerArm','rightHand']
        rig = dict(joint_names=names, joint_parents=np.array([-1,0,0,2,0,4]),
                   joint_offsets=np.zeros((len(names),3)))
        face = dict(eyeBlinkLeft=.89, eyeBlinkRight=.01, apertureLeft=.04, apertureRight=.38,
                    jawOpen=.3, lipGap=.34, mouthSmileLeft=.7, mouthSmileRight=.6, browInnerUp=.15,
                    eyeLookInLeft=0., eyeLookInRight=0., eyeLookOutLeft=0., eyeLookOutRight=0.,
                    eyeLookUpLeft=0., eyeLookUpRight=0., eyeLookDownLeft=0., eyeLookDownRight=0.)
        face = {**dict.fromkeys(DETAILS, 0.), **face, 'browDownLeft': .75}
        points = [dict(name=key, x=x, y=y, score=.95) for key, x, y in
                  [('left_eye',105,60), ('right_eye',65,50)]]
        rows = [dict(ptsMs=40*i, observations=[dict(joints=points)],
                     details=dict(face=face, left=dict(facing=x, direction=np.array([1.,0.,0.]), curls=[0.]*5)))
                for i,x in enumerate(np.linspace(-1, 1, 17))]
        poses = np.tile(np.eye(3), (len(rows),len(names),1,1))
        counts = Counter()
        curves = apply_gestures(rows, poses, rig, .45, counts)
        self.assertEqual(counts['left3D'], len(rows))
        self.assertTrue(np.all(curves[:, EXPRESSIONS.index('blinkLeft')] > .99))
        self.assertEqual(curves[:, EXPRESSIONS.index('blinkRight')].max(), 0.)
        self.assertLess(_expression(dict(face,eyeDetail=.10))[0],.2)
        self.assertGreater(poses[0, 1, 1, 0], .2)
        self.assertGreater(poses[0, 3, 2, 2], .8)
        self.assertLess(poses[-1, 3, 2, 2], -.8)
        self.assertLess(np.max(abs(np.diff(poses[:, 3, 2, 2]))), .2)
        np.testing.assert_allclose(poses[:, 5, 2, 2], 1.)
        with TemporaryDirectory() as temp:
            path = Path(temp)/'action.vrma'
            _write_vrma(path, rig, np.arange(len(rows))*.04, poses, {}, expressions=curves)
            data = path.read_bytes()
            size = struct.unpack_from('<I', data, 12)[0]
            doc = json.loads(data[20:20+size])
            preset = doc['extensions']['VRMC_vrm_animation']['expressions']['preset']
            self.assertEqual(set(preset), set(PRESETS))
            custom = doc['extensions']['VRMC_vrm_animation']['expressions']['custom']
            self.assertEqual(set(custom), set(DETAILS))
            animation = doc['animations'][0]
            self.assertEqual(len({s['input'] for s in animation['samplers']}), 1)
            for name, expected in [('blinkLeft',1.), ('blinkRight',0.), ('browDownLeft',.75), ('browDownRight',0.)]:
                node = (preset | custom)[name]['node']
                target = next(c for c in animation['channels'] if c['target']['node']==node)
                self.assertEqual(target['target']['path'], 'translation')
                accessor = doc['accessors'][animation['samplers'][target['sampler']]['output']]
                offset = 28+size+doc['bufferViews'][accessor['bufferView']]['byteOffset']
                self.assertEqual(struct.unpack_from('<3f', data, offset), (expected, 0., 0.))
