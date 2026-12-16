"""Joint-space regressions for projected movement and articulation."""
from collections import Counter
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'skills/yourpet/scripts'))
from petgen.vrm_body import fit_body
from petgen.vrm_dance import _airborne
from petgen.vrm_gestures import apply_gestures
from petgen.vrm_pivot import pivot_turns
from petgen.source_gestures import _palm


class ArticulationTest(unittest.TestCase):
    def test_finger_fan_mirrors_and_releases_when_the_hand_disappears(self):
        # Four straight fingers. Only the two central rays change their spacing.
        hand = [[0., 0., 0.]]
        for x, spread in ((.7, .48), (.37, .35), (0., -.19), (-.32, -.19), (-.6, -.26)):
            hand.extend([[x+spread*t, -1.-t, 0.] for t in (0., .3, .6, .9)])
        names = ['hips', 'head']
        parents = [-1, 0]
        samples = {}
        for side, sign in (('left', 1), ('right', -1)):
            samples[side] = _palm(np.array(hand)*[-sign, 1., 1.], sign)
            lower = len(names)
            names.extend([side+'LowerArm', side+'Hand'])
            parents.extend([0, lower])
            for digit in ('Index', 'Middle'):
                names.extend(side+digit+k for k in ('Proximal', 'Intermediate', 'Distal'))
                parents.extend([lower+1, len(names)-3, len(names)-2])
        rig = dict(joint_names=names, joint_parents=parents, joint_offsets=np.zeros((len(names), 3)))
        for i, name in enumerate(names):
            if name.endswith('Intermediate'):
                rig['joint_offsets'][i, 0] = .01 if name.startswith('left') else -.01
        rows = [dict(ptsMs=40*i, observations=[dict(joints=[])], details=samples if i < 5 else {})
                for i in range(16)]
        poses = np.tile(np.eye(3), (len(rows), len(names), 1, 1))
        apply_gestures(rows, poses, rig, .45, Counter())
        for side, sign in (('left', 1), ('right', -1)):
            index, middle = [names.index(side+k+'Proximal') for k in ('Index', 'Middle')]
            self.assertGreater(sign*(poses[0, index, 1, 0]-poses[0, middle, 1, 0]), .35)
            np.testing.assert_allclose(poses[-1, index], np.eye(3), atol=1.e-6)

    def test_closed_fingers_fold_against_the_palm_on_both_hands(self):
        # Palm towards the viewer. Negative camera depth at the first
        # knuckle, then the fingertips turn back towards the wrist.
        hand = [[0., 0., 0.], [.3, -.2, -.1], [.6, -.5, -.2],
                [.6, -.8, -.3], [.2, -.9, -.3]]
        for x in (.35, 0., -.32, -.6):
            hand.extend([[x, -1., 0.], [x, -1.15, -.32], [x, -.91, -.4], [x, -.73, -.18]])
        names, parents, samples = ['hips', 'head'], [-1, 0], {}
        for side, sign in (('left', 1), ('right', -1)):
            samples[side] = _palm(np.array(hand)*[sign, 1., 1.], sign)
            start = len(names)
            names.extend(side+k for k in ('LowerArm','Hand','IndexProximal','IndexIntermediate',
                                          'IndexDistal','ThumbMetacarpal','ThumbProximal','ThumbDistal'))
            parents.extend([0,start,start+1,start+2,start+3,start+1,start+5,start+6])
        offsets = np.zeros((len(names), 3))
        offsets[2:10, 0], offsets[10:, 0] = .01, -.01
        rig = dict(joint_names=names, joint_parents=parents, joint_offsets=offsets)
        rows = [dict(ptsMs=0, observations=[dict(joints=[])], details=samples)]
        poses = np.tile(np.eye(3), (1, len(names), 1, 1))
        apply_gestures(rows, poses, rig, .45, Counter())
        for side, sign in (('left', 1), ('right', -1)):
            i = names.index(side+'IndexProximal')
            root, middle, tip = poses[0, i:i+3]
            self.assertGreater(sign*root[2, 0], .6)
            self.assertLess((root @ middle @ tip)[0, 0], -.5)
            self.assertGreater(sign*poses[0, names.index(side+'ThumbMetacarpal'), 2, 0], .65)

    def test_bent_arm_follows_torso_scale_through_a_brief_occlusion(self):
        names = ['hips', 'leftUpperArm', 'leftLowerArm', 'leftHand']
        rest = np.array([[0., 0., 0.], [.10, -.3, 0.], [.28, -.3, 0.], [.46, -.3, 0.]])
        trunk = [[.1, 0., 0.], [-.1, 0., 0.], [.18, -.5, 0.], [-.18, -.5, 0.]]
        arm = [[.18, -.5, 0.], [.37, -.32, -.02], [.18, -.14, .08]]
        rows = [dict(details=dict(body=dict(torso=trunk))) for _ in range(20)]
        for i in (0, 1, 2, 8):
            rows[i]['details']['body']['leftArm'] = arm
        world = np.tile(np.eye(3), (len(rows), len(names), 1, 1))
        fit_body(rows, np.arange(len(rows))*.04, world, names, lambda x, sigma: x, rest)
        reach = .18*(world[:, 1, :, 0]+world[:, 2, :, 0])
        for i in (0, 5, 8):
            np.testing.assert_allclose(reach[i], [0., .216, .048], atol=1.e-6)
            self.assertGreater(world[i, 1, 0, 0], .5)
        np.testing.assert_allclose(world[:, 3], world[:, 2], atol=1.e-6)
        np.testing.assert_allclose(reach[-1], [.36, 0., 0.], atol=1.e-6)

    def test_knee_flexes_in_depth_and_preserves_link_lengths(self):
        names = ['hips', 'spine', 'chest', 'leftUpperLeg', 'leftLowerLeg', 'leftFoot']
        trunk = [[.12, 0., 0.], [-.12, 0., 0.], [.18, -.45, .20], [-.18, -.45, .20]]
        leg = [[.12, 0., 0.], [.12, 0., .43], [.12, .41, .43],
               [.12, .45, .40], [.12, .45, .55]]
        rows = [dict(details=dict(body=dict(torso=trunk, left=leg))) for _ in range(6)]
        world = np.tile(np.eye(3), (len(rows), len(names), 1, 1))
        fit_body(rows, np.arange(len(rows))*.04, world, names, lambda x, sigma: x, None)
        np.testing.assert_allclose(np.linalg.det(world), 1., atol=1.e-6)
        np.testing.assert_allclose(world[2, 3, :, 1], [0., 0., 1.], atol=1.e-6)
        np.testing.assert_allclose(world[2, 4, :, 1], [0., 1., 0.], atol=1.e-6)
        self.assertLess(world[2, 2, 2, 1], world[2, 0, 2, 1])

    def test_lifted_knee_keeps_depth_only_across_a_short_bounded_dropout(self):
        names = ['hips', 'leftUpperLeg', 'leftLowerLeg', 'leftFoot']
        torso = [[.12, 0., 0.], [-.12, 0., 0.], [.18, -.45, 0.], [-.18, -.45, 0.]]
        leg = [[.12, 0., 0.], [.12, 0., .4], [.12, .4, .4],
               [.12, .45, .36], [.12, .45, .53]]
        times = np.arange(15)/30
        rows = [dict(details=dict(body=dict(torso=torso))) for _ in times]
        for i in (3, 4, 5):
            rows[i]['details']['body'].clear()
        for i in (1, 2, 6, 7, 12, 13):
            rows[i]['details']['body']['left'] = leg
        world = np.tile(np.eye(3), (len(rows), len(names), 1, 1))
        fit_body(rows, times, world, names, lambda x, sigma: x, None)
        np.testing.assert_allclose(world[1:8, 1, 2, 1], 1., atol=1e-6)
        np.testing.assert_allclose(world[[0, 8, 9, 10, 11, 14], 1, 2, 1], 0., atol=1e-6)

    def test_foreshortened_shin_survives_a_long_gap_in_shoe_orientation(self):
        names = ['hips', 'leftUpperLeg', 'leftLowerLeg', 'leftFoot']
        torso = [[.12, 0., 0.], [-.12, 0., 0.], [.18, -.45, 0.], [-.18, -.45, 0.]]
        leg = [[.12, 0., 0.], [.12, .4, 0.], [.12, .4, -.4]]
        shoe = [[.12, .4, -.44], [.22, .4, -.32]]
        rows = [dict(details=dict(body=dict(torso=torso, left=leg+shoe if i in (0, 1, 10, 11) else leg)))
                for i in range(12)]
        world = np.tile(np.eye(3), (len(rows), len(names), 1, 1))
        fit_body(rows, np.arange(len(rows))*.04, world, names, lambda x, sigma: x, None)
        np.testing.assert_allclose(world[:, 2, 2, 1], -1., atol=1e-6)
        np.testing.assert_allclose(world[5, 3], np.eye(3), atol=1e-6)
        self.assertGreater(world[0, 3, 0, 2], .5)

    def test_rear_view_wraps_without_a_false_front_pose(self):
        from scipy.ndimage import gaussian_filter1d

        names = ['hips', 'chest', 'head']
        rows = []
        for yaw in np.deg2rad([116, 119, 124, 145, 165, 179, -179, -168, -155]):
            axis = np.array([np.cos(yaw), 0., -np.sin(yaw)])
            shoulders = np.array([0., -.45, 0.])
            trunk = [.12*axis, -.12*axis, shoulders+.18*axis, shoulders-.18*axis]
            rows.append(dict(details=dict(body=dict(torso=trunk))))
        world = np.tile(np.eye(3), (len(rows), len(names), 1, 1))
        fit_body(rows, np.arange(len(rows))*.04, world, names,
                 lambda x, sigma: gaussian_filter1d(x, sigma/.04, axis=0, mode='nearest'), None)
        self.assertTrue(np.all(world[:, :, 2, 2] < -.4))
        self.assertLess(np.max(np.linalg.norm(np.diff(world[:, 0, :, 2], axis=0), axis=1)), .4)

    def test_rear_facing_heel_depth_flip_does_not_reverse_the_toes(self):
        names = ['hips', 'leftUpperLeg', 'leftLowerLeg', 'leftFoot']
        torso = [[-.12, 0., 0.], [.12, 0., 0.], [-.18, -.45, 0.], [.18, -.45, 0.]]
        leg = [[-.12, 0., 0.], [-.12, .4, 0.], [-.12, .8, 0.], [-.12, .85, 0.]]
        # Correct depth, a collapsed vector, then the wrong depth on
        # alternating sides of the branch cut in the estimated heading.
        rows = [dict(details=dict(body=dict(torso=torso, left=leg+[[x, .85, z]])))
                for x, z in [(-.12, -.2), (-.12, 0.), (-.121, .2), (-.119, .2), (-.12, -.2)]]
        world = np.tile(np.eye(3), (len(rows), len(names), 1, 1))
        fit_body(rows, np.arange(len(rows))*.04, world, names, lambda x, sigma: x, None)
        np.testing.assert_allclose(world[:, 3, :, 2], np.tile([0., 0., -1.], (len(rows), 1)), atol=.01)

    def test_visible_toes_constrain_yaw_without_moving_the_other_ankle(self):
        from petgen.vrm_dance import articulate

        names = ['hips', 'head'] + [s+b for s in ('left', 'right') for b in
                                   ('UpperArm', 'LowerArm', 'Hand', 'UpperLeg', 'LowerLeg', 'Foot')]
        rest = np.zeros((len(names), 3))
        rest[[names.index(s+'Foot') for s in ('left', 'right')], 1] = .6
        rig = dict(joint_names=names, joint_parents=[-1]+[0]*(len(names)-1),
                   joint_rest=rest, joint_offsets=rest)
        joints = [dict(name=s+'_'+p, x=sign*x, y=y, score=score)
                  for s, sign in [('left', 1), ('right', -1)]
                  for p, x, y, score in [('shoulder', 18., 10., .95), ('hip', 12., 50., .95),
                                          ('ankle', 13., 130., .95), ('heel', 13., 135., .95),
                                          ('big_toe', 31., 135., .95 if sign > 0 else .1)]]
        rows = [dict(ptsMs=40*i, observations=[dict(joints=joints)]) for i in range(8)]
        poses = np.tile(np.eye(3), (len(rows), len(names), 1, 1))
        articulate(rows, poses, rig, .45)
        self.assertGreater(poses[:, names.index('leftFoot'), 0, 2].min(), .4)
        np.testing.assert_allclose(poses[:, names.index('rightFoot'), 0, 2], 0., atol=1.e-6)

    def test_clearance_requires_two_visible_feet_and_rising_hips(self):
        rows = []
        hips = np.full(24, 100.)
        for i in range(len(hips)):
            rows.append(dict(left_big_toe=dict(y=200., score=.9), right_big_toe=dict(y=200., score=.9)))
            if i in (4, 5, 6, 7, 14, 15, 16, 17):
                rows[-1]['left_big_toe']['y'] -= 15
                hips[i] -= 20
            if 14 <= i <= 17:
                rows[-1]['right_big_toe']['y'] -= 15
        flight = _airborne(rows, .45, hips, 100., .04)
        np.testing.assert_allclose(flight, np.r_[np.zeros(14), [.15]*4, np.zeros(6)])
        self.assertFalse(_airborne(rows, .45, np.zeros_like(hips), 100., .04).any())
        for i in range(14, 18):
            del rows[i]['right_big_toe']
        self.assertFalse(_airborne(rows, .45, hips, 100., .04).any())

    def test_turn_keeps_the_support_foot_and_never_bridges_a_cut(self):
        rig = dict(joint_names=['hips', 'leftFoot', 'leftIndexDistal'], joint_parents=[-1, 0, 0],
                   joint_offsets=np.array([[0., 0., 0.], [.14, .55, 0.], [.35, 0., 0.]]))
        frames = []
        for i, (width, nose) in enumerate([(90, 0), (34, 30), (12, 36), (-67, 0),
                                           (-70, 0), (12, -36), (34, -30), (90, 0)]):
            joints = [dict(name='nose', x=nose, y=-80, score=1.)]
            for side, sign in (('left', 1), ('right', -1)):
                for part, x, y in [('eye', 18., -85.), ('shoulder', width/2, 0.),
                                   ('ankle', 19., 200+sign*40)]:
                    joints.append(dict(name=side+'_'+part, x=x*sign, y=y, score=1.))
            frames.append(dict(shotId=0, ptsMs=100*i, sourceFrameId=str(i), observations=[dict(joints=joints)]))
        selected = {r['sourceFrameId']: r for r in frames}
        times = np.arange(len(frames))/10
        poses = np.tile(np.eye(3), (len(times), 3, 1, 1))
        poses[4, 2] = [[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]
        shift = np.zeros((len(times), 3))
        frames[4]['shotId'] = 1
        self.assertFalse(pivot_turns(frames, selected, rig, times, poses, shift, .45))
        frames[4]['shotId'] = 0
        turns = pivot_turns(frames, selected, rig, times, poses, shift, .45)
        self.assertEqual(turns[0]['support'], 'left')
        self.assertLess(poses[4, 0, 2, 2], -.6)
        self.assertEqual(poses[4, 2, 2, 1], 1.)
        foot = shift + poses[:, 0] @ rig['joint_offsets'][1]
        np.testing.assert_allclose(foot, np.tile(foot[0], (len(foot), 1)), atol=1.e-6)
