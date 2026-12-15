"""Check isolated elbow and wrist detector errors against adjacent source pixels."""
from collections import deque

import cv2
import numpy as np

from .arm_identity import _consecutive, _points, _single_actor


_PARTS = ('shoulder', 'elbow', 'wrist')
_SIDES = ('left', 'right')
_ARM_NAMES = [tuple(f'{side}_{part}' for part in _PARTS) for side in _SIDES]
_MIN_SCORE = .45
_STENCIL = np.array([[x, y] for x in (-7, -4, 0, 4, 7) for y in (-7, -4, 0, 4, 7)], dtype=np.float32)


def _local_flow(before, after, landmarks, minimum_inliers=(9, 12, 12), *, eye_span=None):
    if eye_span is None:
        stencil, tolerance = _STENCIL, 1.
        options = dict(winSize=(15, 15), maxLevel=2,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, .03))
    else:
        # On the selected performer the size of the visible face gives a
        # scale even if the detector put the wrists on a different body.
        stencil, tolerance = _STENCIL*(eye_span/23.), .08*eye_span
        win = int(1.25*eye_span) | 1
        options = dict(winSize=(win, win), maxLevel=3)
    points = (landmarks[:, None, :] + stencil).reshape(-1, 1, 2)
    forward, found, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, **options)
    reverse, recovered, _ = cv2.calcOpticalFlowPyrLK(after, before, forward, None, **options)
    residual = np.linalg.norm(reverse - points, ord=np.inf if eye_span is None else 2, axis=2)
    residual = residual.reshape(len(landmarks), len(stencil))
    bounds = np.array(after.shape[::-1]) - 1
    inside = ((points >= 0) & (points <= bounds) & (forward >= 0) & (forward <= bounds)).all(axis=2)
    usable = ((found.reshape(residual.shape) == 1) & (recovered.reshape(residual.shape) == 1)
              & inside.reshape(residual.shape) & (residual < tolerance))
    offsets = (forward - points).reshape(len(landmarks), len(_STENCIL), 2)
    counts = usable.sum(axis=1)
    locations = np.full_like(landmarks, np.nan)
    # The shoulder only checks alignment. Distal joints need stronger support because they may move.
    for index in np.flatnonzero(counts >= minimum_inliers):
        locations[index] = landmarks[index] + np.median(offsets[index, usable[index]], axis=0)
    return locations, counts


def _angle(first, second):
    length = np.linalg.norm(first) * np.linalg.norm(second)
    return float(np.degrees(np.arccos(np.clip(np.dot(first, second) / max(length, 1e-5), -1., 1.))))


def _isolated_forearm_error(before, current, after):
    old, observed, new = (arm[2] - arm[1] for arm in (before, current, after))
    ends = np.linalg.norm([old, new], axis=1)
    if ends.min() < 1. or ends.max() > 1.7 * ends.min() or _angle(old, new) > 30.:
        return False
    observed_length = np.linalg.norm(observed)
    arm_reach = min(np.linalg.norm(arm[2] - arm[0]) for arm in (before, after))
    shortened_arm = observed_length < .82 * ends.min() and np.linalg.norm(current[2] - current[0]) < .82 * arm_reach
    return (observed_length < .58 * ends.min() or shortened_arm
            or min(_angle(old, observed), _angle(new, observed)) > 42.)


def _arm_evidence(poses, names, scale, images):
    old, observed, new = poses
    forward, left_counts = _local_flow(images[0], images[1], old)
    backward, right_counts = _local_flow(images[2], images[1], new)
    if not np.isfinite([forward, backward]).all():
        return None, 'insufficient-optical-support'
    arm_lengths = np.linalg.norm([np.diff(old, axis=0), np.diff(new, axis=0)], axis=2).mean(axis=0)
    upper, forearm = arm_lengths
    disagreement = np.linalg.norm(forward - backward, axis=1)
    if np.any(disagreement > np.maximum(2., .34 * np.array([upper, upper, forearm]))):
        return None, 'neighbor-tracks-disagree'
    consensus = (forward + backward) / 2.
    if np.linalg.norm(consensus[0] - observed[0]) > .28 * upper:
        return None, 'shoulder-track-disagrees'
    residual = np.minimum(np.linalg.norm(forward - observed, axis=1), np.linalg.norm(backward - observed, axis=1))
    if residual[2] < max(.38 * forearm, 1.25 * disagreement[2]):
        return None, 'detector-position-not-an-outlier'
    move_elbow = residual[1] >= max(.20 * upper, 1.10 * disagreement[1])
    proposed = observed.copy()
    indices = [1, 2] if move_elbow else [2]
    proposed[indices] = consensus[indices]
    width_height = np.array(images[1].shape[::-1])
    if np.any(proposed[2] < 7.) or np.any(proposed[2] >= width_height - 7.):
        return None, 'wrist-at-image-edge'
    segments = np.diff(proposed, axis=0)
    proposed_lengths = np.linalg.norm(segments, axis=1)
    if np.any(proposed_lengths < .65 * arm_lengths) or np.any(proposed_lengths > 1.45 * arm_lengths):
        return None, 'unsupported-arm-length'
    if max(_angle(segments[1], arm[2] - arm[1]) for arm in (old, new)) > 25.:
        return None, 'unsupported-forearm-direction'
    return dict(joints=[dict(name=names[i], xy=(proposed[i] / scale).tolist()) for i in indices],
                neighborWristPixels=(np.array([forward[2], backward[2]]) / scale).tolist(),
                minimumInlierCounts=np.minimum(left_counts, right_counts).tolist()), None


class SelectedArmFlow:
    """Follow a recovered hand backwards through a multi-person overlap."""

    def __init__(self, *, reviewed_selection=False):
        self.reviewed_selection = reviewed_selection
        self.window = deque(maxlen=40)
        self.events = []

    def observe(self, row, joints, threshold):
        image = row['details'].pop('overlapFrame', None)
        actor = row['observations'][0]
        track = actor.get('actorTrackId')
        if image is None or track is None:
            self.window.clear()
            return
        gray, scale = image
        if self.window:
            last, _, previous = self.window[-1]
            if (not _consecutive(last, row) or previous.shape != gray.shape
                    or (not self.reviewed_selection and last['observations'][0]['actorTrackId'] != track)):
                self.window.clear()
        self.window.append((row, joints, gray))
        eyes = ('left_eye', 'right_eye')
        # Ambiguous frames enter only through a reviewed per-frame selection.
        # Trace into them from a clear detection, never the other way round.
        if (actor.get('identityAmbiguous') or len(self.window) < 4 or
                not all(k in joints and joints[k]['score'] >= threshold for k in eyes)):
            return
        markers = _points(joints, eyes)*scale
        span = np.linalg.norm(markers[0]-markers[1])
        if span < 12:
            return
        for side, (_, elbow, wrist) in zip(_SIDES, _ARM_NAMES):
            keys = (wrist, elbow, side+'_hand_0')
            if not all(k in joints and joints[k]['score'] >= max(.55, threshold) for k in keys):
                continue
            tip, bend, palm = _points(joints, keys)*scale
            if np.linalg.norm(tip-markers.mean(axis=0)) > 2.6*span or np.linalg.norm(tip-palm) > .7*span:
                continue
            # Wait for the detector to settle after the overlap. A single
            # good wrist often precedes a usable elbow by several frames.
            previous = (self.window[-2][1], self.window[-3][1])
            if any(k not in p or p[k]['score'] < max(.55, threshold) for p in previous for k in keys):
                continue
            # An abrupt jump from a poorly supported, low wrist to the
            # temple can be a change of owner. Verify the actual pixels.
            if not any(row['ptsMs']-prev['ptsMs'] <= 300 and wrist in p and p[wrist]['score'] < threshold
                       and p[wrist]['y']*scale-tip[1] > 3*span for prev,p,_ in reversed(self.window)):
                continue
            points = np.vstack([tip, bend, markers])
            newer = gray
            changes = []
            track_elbow = True
            for past, p, older in reversed(list(self.window)[:-1]):
                if row['ptsMs']-past['ptsMs'] > 800 or not all(k in p for k in (*eyes, wrist, elbow)):
                    break
                if min(p[k]['score'] for k in eyes) < threshold or 'trackedFrom' in p[wrist]:
                    break
                prediction, counts = _local_flow(newer, older, points, (10, 8, 10, 10), eye_span=span)
                if (not np.isfinite(prediction[[0, 2, 3]]).all()
                        or np.linalg.norm(prediction[2:]-_points(p, eyes)*scale, axis=1).max() > .55*span):
                    break
                # At the start of a reach the cuff often occludes the
                # elbow. Never infer a new elbow from the wrist alone.
                track_elbow = track_elbow and counts[1] >= 8
                if not track_elbow:
                    prediction[1] = _points(p, (elbow,))[0]*scale
                points, newer = prediction, older
                observed = _points(p, (wrist, elbow))*scale
                if observed[0,1]-points[0,1] < 2*span and p[wrist]['score'] >= threshold:
                    if changes:
                        break
                    continue
                if ((track_elbow and np.linalg.norm(points[0]-points[1]) > 4.5*span) or
                        np.linalg.norm(points[0]-points[2:].mean(axis=0)) > 4.5*span):
                    break
                changes.append((past, p, points[:2 if track_elbow else 1]/scale))
            if len(changes) < 2 or not any(p[wrist]['y']-xy[0,1] > 2*span/scale for _,p,xy in changes):
                continue
            for past, p, xy in changes:
                for name, (x,y) in zip((wrist, elbow), xy):
                    joint = p[name]
                    joint['detector'] = dict(joint)
                    joint.update(x=float(x), y=float(y), score=threshold, trackedFrom=row['sourceFrameId'])
                    joint.pop('worldXYZ', None)
                    joint.pop('worldScore', None)
                # The original finger crop and depth belong to the rejected arm.
                for name, joint in p.items():
                    if name.startswith(side+'_hand_'):
                        joint['score'] = 0.
                past['details'].pop(side, None)
                past['details'].get('body', {}).pop(side+'Arm', None)
                past.setdefault('trackedArms', []).append(side)
            self.events.append(dict(side=side, anchor=row['sourceFrameId'], frames=len(changes),
                                    startMs=changes[-1][0]['ptsMs'], endMs=changes[0][0]['ptsMs']))


class SourceArmFlow:
    """Collect 2D arm evidence in one decode pass and apply it after actor association."""

    def __init__(self):
        self._window = deque(maxlen=3)
        self._candidates = {}
        self._rejected = {}
        self._eligible = 0

    def observe(self, rgb, frame):
        actor = _single_actor(frame)
        if actor is None:
            self._window.clear()
            return
        self._window.append((rgb, frame, {joint['name']: joint for joint in actor['joints']}))
        if len(self._window) != 3:
            return
        (before_rgb, before, old), (rgb, middle, current), (after_rgb, after, new) = self._window
        if (not _consecutive(before, middle) or not _consecutive(middle, after)
                or rgb.shape != before_rgb.shape or rgb.shape != after_rgb.shape):
            return
        shoulders = tuple(names[0] for names in _ARM_NAMES)
        if any(name not in row or row[name]['score'] < _MIN_SCORE
               for row in (old, current, new) for name in shoulders):
            return
        scale = min(1., 960. / max(rgb.shape[:2]))
        axes = [np.diff(_points(row, shoulders), axis=0)[0] * scale for row in (old, current, new)]
        if min(np.linalg.norm(axes, axis=1)) < 5. or max(
                _angle(axes[0], axes[1]), _angle(axes[1], axes[2]), _angle(axes[0], axes[2])) > 35.:
            return
        self._eligible += 1
        candidates = []
        for side, names in zip(_SIDES, _ARM_NAMES):
            if (not all(name in current for name in names)
                    or any(name not in row or row[name]['score'] < _MIN_SCORE for row in (old, new) for name in names)):
                continue
            points = tuple(_points(row, names) * scale for row in (old, current, new))
            if _isolated_forearm_error(*points):
                candidates.append((side, names, points))
        if not candidates:
            return
        images = tuple(cv2.cvtColor(cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                                   if scale < 1. else image, cv2.COLOR_RGB2GRAY)
                       for image in (before_rgb, rgb, after_rgb))
        frame_id = middle['sourceFrameId']
        anchors = [before['sourceFrameId'], after['sourceFrameId']]
        for side, names, points in candidates:
            proposal, rejected = _arm_evidence(points, names, scale, images)
            if rejected is not None:
                self._rejected[rejected] = self._rejected.get(rejected, 0) + 1
            if proposal is not None:
                for joint in proposal['joints']:
                    name = joint['name']
                    joint['neighborScores'] = [old[name]['score'], new[name]['score']]
                self._candidates.setdefault(frame_id, []).append(dict(side=side, sourceAnchors=anchors, **proposal))

    def finish(self, frames, *, excluded_frame_ids=()):
        reviewed = {frame['sourceFrameId']: _single_actor(frame) for frame in frames}
        excluded = set(excluded_frame_ids)
        events = []
        for frame_id, sides in self._candidates.items():
            actor = reviewed[frame_id]
            anchors = sides[0]['sourceAnchors']
            group = [actor, *(reviewed[stamp] for stamp in anchors)]
            if (any(stamp in excluded for stamp in [frame_id, *anchors]) or any(person is None for person in group)
                    or actor.get('actorTrackId') is None
                    or any(person.get('actorTrackId') != actor['actorTrackId'] for person in group)):
                self._rejected['unverified-actor-or-arm-identity'] = self._rejected.get('unverified-actor-or-arm-identity', 0) + len(sides)
                continue
            joints = {joint['name']: joint for joint in actor['joints']}
            for side in sides:
                for change in side['joints']:
                    joint = joints[change['name']]
                    change['original'] = dict(joint)
                    joint['x'], joint['y'] = change['xy']
                    # The pixel agreement establishes eligibility. The adjacent detector scores
                    # cap the recovered observation's effective score.
                    joint['score'] = min(change['neighborScores'])
                    joint.pop('worldXYZ', None)
                    joint.pop('worldScore', None)
            actor['sourceArmFlowSupport'] = sides
            events.append(dict(sourceFrameId=frame_id, arms=sides))
        self._window.clear()
        return dict(method='two-neighbor-pyramidal-lk', eligibleWindows=self._eligible,
                    changedFrames=len(events), rejected=self._rejected, events=events)
