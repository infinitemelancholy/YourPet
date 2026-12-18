import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/yourpet/scripts'))
from petgen.chat import _foreground_track
from petgen.chat_review import WristReview, improves_head_clearance
from petgen.vrm_dance import _support_track, articulate
from petgen.vrm_footwear import shared_foot_boxes, space_steps as _space_steps
from petgen.vrm_export import frame_count
from petgen.vrm_fit_motion import _wrist_envelope, _paired_reach
from petgen.vrm_reference_motion import (
    _arm_support, _clipped_edge, _direction_coverage, _steady_directions, _tracked_torso,
)


class ChatMotionTest(unittest.TestCase):
    def test_clearer_cuff_can_keep_the_same_occluded_hand_on_a_turn(self):
        def playback(hits, hidden=14, missed=0, skirt=0):
            dance = dict(armHeadIntersectionFrames=hits, missingHands=[hidden, 9],
                         maxLimbLengthChange=1e-8, skirtLegIntersectionFrames=skirt, firstReviewSeconds=3.)
            return dict(dance=dance, wristReview=dict(missed=[0, missed], extra=[0, 0]))

        first = playback([0, 3])
        self.assertTrue(improves_head_clearance(first, playback([0, 0])))
        self.assertFalse(improves_head_clearance(first, playback([0, 0], hidden=15)))
        self.assertFalse(improves_head_clearance(first, playback([0, 0], missed=1)))
        self.assertFalse(improves_head_clearance(first, playback([0, 0], skirt=1)))
        self.assertFalse(improves_head_clearance(first, playback([1, 0])))

    def test_shoe_clearance_combines_asymmetric_footwear_only_on_matching_legs(self):
        names = ['hips', 'leftUpperLeg', 'leftLowerLeg', 'leftFoot',
                 'rightUpperLeg', 'rightLowerLeg', 'rightFoot']
        legs = np.array([[0, 0, 0], [1, 0, 0], [1, 2, 0], [1, 4, 0],
                         [-1, 0, 0], [-1, 2, 0], [-1, 4, 0]], float)
        flat = dict(joint_names=names, joint_rest=legs,
                    foot_boxes=np.array([[[0, 0, 0], [1, 1, 2]]]*2))
        boots = dict(joint_names=names, joint_rest=legs + [0, 1, 0],
                     foot_boxes=np.array([[[1, 0, 1], [2, 1, 2]], [[0, 0, -2], [1, 1, 1]]]))
        bounds = shared_foot_boxes([flat, boots])
        np.testing.assert_allclose(bounds, [[[1, 0, .5], [2, 1, 2.5]], [[0, 0, -.5], [1, 1, 2.5]]])
        boots['joint_rest'][3, 1] += .5
        with self.assertRaisesRegex(ValueError, 'different leg rigs'):
            shared_foot_boxes([flat, boots])

    def test_brow_reach_follows_each_wrist_and_releases_during_a_gap(self):
        wrists = WristReview()
        for time, height in [(0., 70), (2/60, 44), (5/60, 44), (19/60, 47)]:
            points = dict(left_eye=48, right_eye=52, left_shoulder=150, right_shoulder=150,
                          left_wrist=height, right_wrist=32)
            wrists.observe(time, {k: dict(y=y, score=.2 if k == 'right_wrist' else 1.)
                                  for k, y in points.items()}, .45)
        clock = [0., 1/60, 2/60, 3/60, 5/60, 5/60+.04, .20, 19/60]
        cue = np.array(_wrist_envelope(clock, wrists.levels))
        np.testing.assert_allclose(cue[:,0,0], [-.2, -.07, .06, .06, .06, .06, 0., .03])
        np.testing.assert_allclose(cue[:,0,1], [1., 1., 1., 1., 1., .5, 0., 1.])
        self.assertFalse(cue[:,1].any())
        self.assertFalse(np.any(_wrist_envelope(clock, ())))
        # A falling wrist is still just above the eyes on its last high
        # exposure. The output tick is a few milliseconds later.
        levels = [(.0099, [.007, None]), (.0433, [-.12, None])]
        cue = _wrist_envelope([1/60, 2/60, 3/60], levels)
        np.testing.assert_allclose([p[0][0] for p in cue], [.007, -.0565, -.12])

    def test_half_frame_wrist_and_terminal_pose_use_the_export_clock(self):
        # 16 fps sampled at 60 fps puts the sixth exposure at 22.5 ticks.
        times = [i/60 for i in range(29)] + [.50]
        samples = [(5/16, [.14, None]), (6/16, [.028, None]), (7/16, [-.45, None]),
                   (.49, [.4, None])]
        cue = _wrist_envelope(times, samples)
        self.assertAlmostEqual(cue[23][0][0], .028)
        self.assertAlmostEqual(cue[-1][0][0], .4)
        wrists = WristReview()
        wrists.observations = [(t, 0, pair[0] > 0) for t, pair in samples]
        poses = [[level > 0 for level, _ in row] for row in cue]
        self.assertIsNone(wrists.compare(times, poses)['firstReviewSeconds'])

    def test_cuff_contact_keeps_one_solution_across_the_gesture(self):
        # A few tightly spaced source keys must not produce a wrist jump.
        times = [0., .003, .007, .02, .04, .06, .08, .10, .12, .14, .16, .18, .20, .22]
        order = [1, 1, 1, None, 0, 1, 1, 1, 0, None, 1, 1, 1, -1]
        frames = [dict(base=i) if value is None else
                  dict(base=i, reach=i+100, gain=.01, order=value) for i, value in enumerate(order)]
        poses, restored = _paired_reach(times, frames)
        self.assertEqual(restored, 1)
        self.assertEqual(poses, [0, 1, 2, 3, 104, 105, 106, 107, 108, 9, 10, 11, 12, 13])
        # Keep the ordinary fit if the new reach puts the wrists farther apart
        # than the projected source, even when their order improves.
        frames[6]['gain'] = -.06
        self.assertEqual(_paired_reach(times, frames), (list(range(len(times))), 0))

    def test_weak_wrist_needs_local_agreement_on_the_selected_actor(self):
        rows = []
        for i in range(30):
            # Both arms establish scale. Only the left wrist fades during the lift.
            joints = [dict(name=side+'_'+joint, x=60, y=height,
                           score=.8 if side == 'right' or joint != 'wrist' else .34 if i == 15 else .27)
                      for side in ('left', 'right')
                      for joint, height in [('shoulder', 40), ('elbow', 60), ('wrist', 80)]]
            rows.append(dict(ptsMs=i*33., durationMs=33., width=120, height=120, detectionState='detected',
                             observations=[dict(actorTrackId='first', joints=joints)]))
        recovered = _arm_support(rows, .45)
        self.assertEqual(recovered[16], {('leftLowerArm', 'leftHand')})
        self.assertNotIn(10, recovered)
        wrist = rows[16]['observations'][0]['joints'][2]
        self.assertEqual(wrist['score'], .27)
        wrist['y'] = 40
        self.assertNotIn(16, _arm_support(rows, .45))
        wrist['y'] = 80
        rows[16]['interpolationBreakBefore'] = True
        self.assertNotIn(16, _arm_support(rows, .45))
        del rows[16]['interpolationBreakBefore']
        for row in rows[16:]:
            row['observations'][0]['actorTrackId'] = 'second'
        self.assertNotIn(16, _arm_support(rows, .45))

    def test_direction_coverage_separates_held_people_and_local_gaps_on_the_source_clock(self):
        frames = [dict(ptsMs=700+i*40, durationMs=40, sourceFrameId=str(i), shotId=int(i>=2)) for i in range(10)]
        selected = {str(i): {} for i in range(10) if i != 3}
        for i, kind in enumerate(('direct', 'supported', 'interpolated'), 7):
            selected[str(i)]['leftLowerArm'] = kind
        report = _direction_coverage(frames, selected, 700, ['leftLowerArm'], set())
        self.assertEqual(report['firstReviewSeconds'], .12)
        self.assertEqual(report['longGaps'], ['leftLowerArm'])
        self.assertEqual(report['bones']['leftLowerArm'], dict(direct=1, supported=1, interpolated=1,
                         fallback=6, longestFallbackSeconds=[.16, .28]))

    def test_entry_pose_requires_a_contiguous_view_at_the_boundary(self):
        def row(t, left, names):
            actor = dict(bbox=[left, 8, 55, 86], joints=[dict(name=k, score=.8) for k in names])
            return dict(width=100, height=100, observations=[actor], ptsMs=t, durationMs=40)

        torso = ['left_shoulder', 'left_hip', 'right_shoulder', 'right_hip']
        entering = row(0, 0, torso[:2])
        visible = row(40, 4, torso + ['nose', 'left_ear', 'right_ear', 'left_elbow', 'right_elbow'])
        self.assertEqual(_clipped_edge([entering, visible], .45), 1)
        self.assertEqual(_clipped_edge([row(0, 5, torso), visible], .45), 0)
        self.assertEqual(_clipped_edge([entering, dict(visible, ptsMs=80)], .45), 0)
        cut = dict(visible, interpolationBreakBefore=True)
        self.assertEqual(_clipped_edge([entering, cut], .45), 0)
        self.assertEqual(_clipped_edge([dict(entering, ptsMs=80), visible], .45), 1)

    def test_edge_visitors_do_not_override_a_continuous_dancer(self):
        def person(track, x):
            names = ['left_hip', 'right_hip', 'left_shoulder', 'left_knee', 'left_ankle']
            return dict(actorTrackId=track, inferenceKind='detected-person', bbox=[x-10, 10, x+10, 90],
                        joints=[dict(name=k, x=x, y=40, score=.8) for k in names])

        rows = [dict(sourceFrameId=str(i), shotId=0, width=100, height=100,
                     observations=[person('lead', 45+i%2), person('visitor', 6)][::(-1)**i])
                for i in range(12)]
        self.assertEqual(_foreground_track(rows), ('lead', {str(i): i%2 for i in range(12)}))
        rows[5]['observations'][0] = person('visitor', 44)
        self.assertIsNone(_foreground_track(rows))
        for i, row in enumerate(rows):
            row['observations'][1-i%2] = person('other', 70)
        self.assertIsNone(_foreground_track(rows))

    def test_weak_pose_needs_matching_torso_landmarks_to_continue(self):
        def row(x, shoulder_score):
            points = [dict(name='left_hip', x=45, y=56, score=.38),
                      dict(name='left_shoulder', x=x, y=31, score=shoulder_score)]
            return dict(observations=[dict(joints=points, bbox=[20, 10, 80, 90])])

        first = row(41, .36)
        self.assertTrue(_tracked_torso(first, row(45, .33)))
        self.assertFalse(_tracked_torso(first, row(64, .33)))
        self.assertFalse(_tracked_torso(first, row(41, .09)))

    def test_nested_pose_and_a_gap_keep_one_track_without_filling_the_gap(self):
        names = ['nose', 'left_eye', 'right_eye', 'left_shoulder', 'right_shoulder',
                 'right_wrist', 'left_hip', 'right_hip', 'left_knee', 'left_ankle']
        points = [dict(name=k, x=50+i, y=16+6*i, score=.8) for i, k in enumerate(names)]
        lead = dict(actorTrackId='solo', inferenceKind='detected-person', bbox=[35, 8, 67, 94], joints=points)
        second = dict(lead, actorTrackId='also', bbox=[4, 0, 96, 100], joints=points[:6])
        rows = [dict(sourceFrameId=str(i), shotId=1, width=100, height=100,
                     observations=[lead]) for i in range(15)]
        rows[3]['observations'] = []
        rows[8]['observations'] = [second, lead]
        self.assertEqual(_foreground_track(rows), ('solo', None))
        second['joints'].append(dict(name='right_ankle', x=20, y=75, score=.7))
        self.assertIsNone(_foreground_track(rows))
        second['joints'].pop()
        second['identityAmbiguous'] = True
        self.assertIsNone(_foreground_track(rows))

    def test_float32_source_end_does_not_add_a_frame(self):
        self.assertEqual(frame_count(float(np.float32(149 / 30)), 60), 298)
        self.assertEqual(frame_count(30., 60), 1800)
        self.assertEqual(frame_count(4.968, 60), 299)

    def test_joined_feet_and_crossed_feet_use_different_axes(self):
        rig = dict(joint_names=['hips', 'leftUpperLeg', 'leftLowerLeg', 'leftFoot',
                               'rightUpperLeg', 'rightLowerLeg', 'rightFoot'],
                   joint_rest=np.array([[0, 0, 0], [.1, 0, 0], [.1, .35, 0], [.1, .7, 0],
                                        [-.1, 0, 0], [-.1, .35, 0], [-.1, .7, 0]]),
                   foot_boxes=np.array([[[0, 0, 0], [.085, .08, .12]]]*2))
        count = 33
        worlds = np.tile(np.eye(3), (count, 7, 1, 1))
        worlds[:, 1:3] = Rotation.from_euler('z', .18).as_matrix()
        worlds[:, 4:6] = Rotation.from_euler('z', -.18).as_matrix()
        ankles = np.tile([[2., 100.], [-2., 98.]], (count, 1, 1))
        ankles[12:21, 0, 0] = -20.
        # One depth observation puts the leading foot behind the other.
        # At that instant the soles are apart, but the path crosses twice.
        worlds[16, 1:3] = Rotation.from_euler('x', -.52).as_matrix() @ worlds[16, 1:3]
        worlds[16, 4:6] = Rotation.from_euler('x', .52).as_matrix() @ worlds[16, 4:6]
        _space_steps(worlds, rig, ankles, 100., np.zeros((count, 2)), 1/30)
        left, right = worlds[:, 1] @ [0, .7, 0], worlds[:, 4] @ [0, .7, 0]
        gap = left-right+[.2, 0, 0]
        self.assertGreater(gap[0, 0], .17)
        self.assertLess(gap[16, 0], 0)
        self.assertGreater(gap[15:18, 2].min(), .2)
        np.testing.assert_allclose(np.linalg.norm(left, axis=1), .7)
        np.testing.assert_allclose(np.linalg.norm(right, axis=1), .7)

    def test_stance_turning_through_a_rear_view_preserves_the_leg_chains(self):
        names = ['hips'] + [s+b for s in ('left','right') for b in ('UpperLeg','LowerLeg','Foot')]
        rest = [[0,0,0]] + [[x,y,0] for x in (.12,-.12) for y in (0.,.09,.18)]
        rig = dict(joint_names=names, joint_rest=np.array(rest),
                   foot_boxes=np.array([[[0.,.02,.01],[.085,.04,.09]]]*2))
        angles = np.linspace(0, 2*np.pi, 31)
        yaw = Rotation.from_euler('y', angles).as_matrix()
        worlds = np.repeat(yaw[:, None], len(names), axis=1)
        ankles = np.zeros((len(yaw), 2, 2))
        ankles[:, :, 0] = np.cos(angles)[:, None]*[28., -28.]
        soles = _space_steps(worlds, rig, ankles, 200., None, 1/30, toe_out=False)
        for chain in worlds.transpose(1,0,2,3):
            np.testing.assert_allclose(chain, yaw, atol=1e-12)
        np.testing.assert_allclose(soles[:, 0], yaw @ [0.,.06,.01], atol=1e-12)

    def test_turned_shoe_corners_clear_during_a_short_approach(self):
        names = ['hips'] + [s+b for s in ('left','right') for b in ('UpperLeg','LowerLeg','Foot')]
        rig = dict(joint_names=names,
                   joint_rest=np.array([[0,0,0]] + [[x,y,0] for x in (.08,-.08) for y in (0.,.3,.6)]),
                   foot_boxes=np.array([[[0.,0.,0.],[.04,.05,.10]]]*2))
        count = 17
        worlds = np.tile(np.eye(3), (count, len(names), 1, 1))
        turn = Rotation.from_euler('y', np.linspace(-.82, .82, count)).as_matrix()
        worlds[:, [3,6]] = turn[:, None]
        ankles = np.tile([[8., 100.], [-8., 100.]], (count, 1, 1))
        _space_steps(worlds, rig, ankles, 100., np.ones((count,2)), 1/30, toe_out=False)
        separation = .16 + ((worlds[:,1]-worlds[:,4]) @ [0,.6,0])[:,0]
        corners = 2*(np.abs(turn[:,0]) @ [.04,.05,.10])
        self.assertTrue(np.all(separation >= corners))
        np.testing.assert_allclose(worlds[:,3], turn)
        np.testing.assert_allclose(worlds[:,6], turn)

    def test_weight_transfer_follows_only_the_supporting_foot(self):
        feet = np.column_stack((np.linspace(0, .1, 31), np.linspace(.2, 0, 31)))
        contacts = np.column_stack((np.ones(31), np.zeros(31)))
        travel = _support_track(np.zeros(31), feet, contacts, np.full(30, 1/30))
        self.assertLess(np.ptp(travel + feet[:, 0]), np.ptp(feet[:, 0]))
        feet[:, 1] = 0
        same_support = _support_track(np.zeros(31), feet, contacts, np.full(30, 1/30))
        np.testing.assert_allclose(same_support, travel)
        no_contact = _support_track(np.zeros(31), feet, contacts * 0, np.full(30, 1/30))
        np.testing.assert_allclose(no_contact, 0)

    def test_cropped_ankles_still_leave_room_for_the_actual_shoes(self):
        names = ['hips'] + [s+b for s in ('left','right') for b in ('UpperLeg','LowerLeg','Foot')]
        rig = dict(joint_names=names, joint_parents=np.array([-1,0,1,2,0,4,5]),
                   joint_rest=np.array([[0,0,0]] + [[x,y,0] for x in (.08,-.08) for y in (0.,.3,.6)]),
                   foot_boxes=np.array([[[0.,.02,0.],[.06,.04,.08]]]*2))
        for count in (1, 2, 30):
            rows = [dict(ptsMs=i*40., durationMs=40., observations=[dict(joints=[])]) for i in range(count)]
            poses = np.tile(np.eye(3), (count, len(names), 1, 1))
            poses[:, [1,4]] = Rotation.from_euler('z', [.12, -.12]).as_matrix()
            before = poses.copy()
            root = articulate(rows, poses, rig, .45, broad_feet=True)
            np.testing.assert_allclose(root, 0)
            np.testing.assert_array_equal(poses[:,0], before[:,0])
            ankles = []
            for i in (1, 4):
                thigh = poses[:,i]
                shin = thigh @ poses[:,i+1]
                np.testing.assert_allclose(shin @ poses[:,i+2], before[:,i], atol=1e-12)
                ankles.append(rig['joint_rest'][i] + (thigh+shin) @ [0., .3, 0.])
            self.assertTrue(np.all(ankles[0][:,0]-ankles[1][:,0] >= .12))

    def test_sole_turn_is_balanced_in_depth_and_sideways(self):
        names = ['hips'] + [s+b for s in ('left','right') for b in ('UpperLeg','LowerLeg','Foot')]
        rig = dict(joint_names=names,
                   joint_rest=np.array([[0,0,0]] + [[x,y,0] for x in (.2,-.2) for y in (0.,.3,.6)]),
                   foot_boxes=np.array([[[0.,.02,.06],[.04,.05,.12]]]*2))
        count = 31
        worlds = np.tile(np.eye(3), (count, len(names), 1, 1))
        worlds[:,3] = Rotation.from_euler('y', np.linspace(0., 1., count)).as_matrix()
        ankles = np.tile([[20., 100.], [-20., 80.]], (count, 1, 1))
        contact = np.tile([1., 0.], (count, 1))
        soles = _space_steps(worlds, rig, ankles, 100., contact, 1/30)
        # Both ankles are stationary, but the long toe swings in an arc.
        np.testing.assert_allclose(soles[:,0,1], .07)
        xz = soles[:, :, ::2]
        drift = np.ptp(xz[:,0], axis=0)
        self.assertTrue(np.all(drift > .02))
        root = _support_track(np.zeros((count,2)), xz, contact, np.full(count-1, 1/30),
                              anchor=.32, damping=.065)
        self.assertTrue(np.all(np.ptp(xz[:,0]+root, axis=0) < .5*drift))

    def test_projected_elbow_does_not_wind_around_shoulder(self):
        rig = dict(joint_parents=np.array([-1]), joint_names=['leftUpperArm'])
        angle = np.r_[np.zeros(4), np.linspace(0, 360, 6), np.full(4, 360.)]
        poses = Rotation.from_euler('z', angle, degrees=True).as_matrix()[:, None]
        result = _steady_directions(poses, np.arange(len(angle))*1000/30, rig)
        excursion = np.arctan2(result[:, 0, 1, 0], result[:, 0, 0, 0])
        self.assertLess(np.max(np.abs(excursion)), np.pi / 2)
