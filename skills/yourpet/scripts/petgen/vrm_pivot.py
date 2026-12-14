"""Recognize a supported full turn from two profiles bracketed by the same stance."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import label
from scipy.spatial.transform import Rotation


def pivot_turns(frames, selected, rig, times, samples, travel, threshold):
    """Resolve one-foot pivots where foreshortening swaps the apparent left and right legs."""
    seconds = np.array([row['ptsMs']-frames[0]['ptsMs'] for row in frames])/1000.
    torso = np.full((len(frames), 5), np.nan)
    for i, row in enumerate(frames):
        if row['sourceFrameId'] not in selected:
            continue
        joints = selected[row['sourceFrameId']]['observations'][0]['joints']
        p = {j['name']: np.array([j['x'], j['y']]) for j in joints if j['score'] >= threshold}
        if not all(k in p for k in ('left_shoulder', 'right_shoulder', 'nose')):
            continue
        left, right = p['left_shoulder'], p['right_shoulder']
        torso[i, :2] = left[0]-right[0], p['nose'][0]-(left[0]+right[0])*.5
        if 'left_eye' in p and 'right_eye' in p:
            torso[i, 2] = p['left_eye'][0]-p['right_eye'][0]
        if 'left_ankle' in p and 'right_ankle' in p:
            torso[i, 3:] = p['left_ankle'][1]-p['right_ankle'][1], max(p['left_ankle'][1], p['right_ankle'][1])
    width, nose, eyes, stance, floor = torso.T
    if not np.any(width > 0):
        return []
    span = np.nanpercentile(width, 90)
    front = (width > .83*span) & (abs(nose) < .19*span) & (eyes > .10*span)
    side = (abs(width) < .53*span) & (abs(nose) > .24*span)
    groups, count = label(~front)
    turns = []
    for event in range(1, count+1):
        indices = np.flatnonzero(groups == event)
        a, b = indices[0]-1, indices[-1]+1
        if a < 0 or b == len(frames) or seconds[b]-seconds[a] < .32:
            continue
        if any(r['shotId'] != frames[a]['shotId'] or
               (r['observations'] and r['sourceFrameId'] not in selected) for r in frames[a:b+1]):
            continue
        # Resolve handedness only at the two frontal observations. The same
        # leg must be off the ground before and after the occlusion.
        if not (abs(stance[a]) > .34*span and stance[a]*stance[b] > 0 and
                abs(stance[b]) > .34*span and abs(floor[a]-floor[b]) < .42*span):
            continue
        profiles = indices[side[indices]]
        if len(profiles) < 4:
            continue
        direction = np.sign(nose[profiles[0]])
        first = profiles[nose[profiles]*direction > 0]
        second = profiles[nose[profiles]*direction < 0]
        if min(len(first), len(second)) < 2:
            continue
        u, v = first[np.argmin(abs(width[first]))], second[np.argmin(abs(width[second]))]
        if v-u < 3 or not .19 < seconds[v]-seconds[u] < 2.4:
            continue
        # Looking left then right is insufficient. Look for a reversed
        # shoulder span or a lost silhouette between opposite profiles.
        rear = (width[u:v] < -.35*span) | np.array([not r['observations'] for r in frames[u:v]])
        if rear.sum() < 2:
            continue
        lo, hi = np.searchsorted(times, seconds[[a, b]])
        t = times[lo:hi+1]
        phase = PchipInterpolator(seconds[[a, u, v, b]], [0., .5, 1.5, 2.])(t)
        angle = direction*np.pi*phase
        fraction = (t-t[0])/(t[-1]-t[0])
        # Resolve ambiguous body segments in the turning frame. Fingers
        # are already local to the palm and keep their measured curves.
        poses = samples[lo:hi+1]
        body = [j for j, name in enumerate(rig['joint_names'])
                if not name.endswith(('Metacarpal', 'Proximal', 'Intermediate', 'Distal'))]
        rest = poses[0, body]
        arc = Rotation.from_matrix(poses[-1, body] @ rest.transpose(0, 2, 1)).as_rotvec()
        delta = Rotation.from_rotvec((fraction[:, None, None]*arc).reshape(-1, 3))
        poses[:, body] = delta.as_matrix().reshape(len(t), len(body), 3, 3) @ rest
        poses[:, 0] = Rotation.from_euler('y', angle).as_matrix() @ poses[:, 0]
        support = 'left' if stance[a] > 0 else 'right'
        foot = rig['joint_names'].index(support+'Foot')
        offset = np.zeros((len(t), 3))
        while foot > 0:
            offset = poses[:, foot] @ offset[:, :, None]
            offset = offset[:, :, 0] + rig['joint_offsets'][foot]
            foot = rig['joint_parents'][foot]
        offset = (poses[:, 0] @ offset[:, :, None])[:, :, 0]
        anchors = travel[[lo, hi]]+offset[[0, -1]]
        travel[lo:hi+1] = anchors[0]+fraction[:, None]*(anchors[1]-anchors[0])-offset
        turns.append(dict(start=float(t[0]), end=float(t[-1]), support=support,
                          radians=float(angle[-1]), rearSamples=int(rear.sum())))
    return turns
