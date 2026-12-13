"""Transfer the selected performer's expression, head roll and hand articulation per shot."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation


PRESETS = ('blinkLeft', 'blinkRight', 'aa', 'happy', 'surprised', 'lookLeft', 'lookRight', 'lookUp', 'lookDown')
DETAILS = tuple(feature+side for feature in (
    'browDown', 'browOuterUp', 'eyeSquint', 'eyeWide', 'mouthSmile', 'mouthFrown',
    'mouthUpperUp', 'mouthStretch', 'mouthPress') for side in ('Left', 'Right')) + (
    'browInnerUp', 'mouthPucker', 'mouthFunnel')
EXPRESSIONS = PRESETS + DETAILS


def _expression(face):
    # Treat lids independently. Small changes near the open-eye baseline are tracker noise.
    ratios = np.array([face['apertureLeft'], face['apertureRight']])
    lids = np.maximum(np.clip((.27-ratios)/.16, 0., 1.),
                      np.clip((np.array([face['eyeBlinkLeft'], face['eyeBlinkRight']])-.32)/.36, 0., 1.))
    lids *= np.clip((face.get('eyeDetail',1.)-.09)/.07,0.,1.)
    smile = (face['mouthSmileLeft']+face['mouthSmileRight'])*.5
    x = .5*(face['eyeLookOutLeft']+face['eyeLookInRight']-face['eyeLookInLeft']-face['eyeLookOutRight'])
    y = .5*(face['eyeLookUpLeft']+face['eyeLookUpRight']-face['eyeLookDownLeft']-face['eyeLookDownRight'])
    gape = max(face['jawOpen']*1.55, face['lipGap'])
    return np.clip([*lids, gape, smile, face['browInnerUp']*(1.-smile),
                    x, -x, y, -y, *(face[name] for name in DETAILS)], 0., 1.)


def _sample(values, times, sigma, rest):
    """Bridge short holes. Ease toward the rest pose instead of extending a turn across a gap."""
    valid = np.array([x is not None for x in values])
    idx = np.flatnonzero(valid)
    if not len(idx):
        return np.broadcast_to(rest, (len(times), *np.shape(rest)))
    measured = np.array([values[i] for i in idx])
    shape = measured.shape[1:]
    linear = np.column_stack([np.interp(times, times[idx], col) for col in measured.reshape(len(idx), -1).T])
    linear = linear.reshape(len(times), *shape)
    nearest = np.searchsorted(idx, np.arange(len(times)))
    a, b = idx[np.maximum(0, nearest-1)], idx[np.minimum(nearest, len(idx)-1)]
    distance = np.minimum(abs(times-times[a]), abs(times-times[b]))
    weight = np.clip((.18-distance)/.12, 0., 1.).reshape(len(times), *([1]*len(shape)))
    curve = rest + weight*(linear-rest)
    if len(times) == 1:
        return curve
    return gaussian_filter1d(curve, sigma/np.median(np.diff(times)), axis=0, mode='nearest')


def _reach_face(side, points, times, poses, world, rig, axis):
    """Map the middle knuckle relative to the eyes, retaining both link lengths."""
    names, parents = rig['joint_names'], rig['joint_parents']
    upper, lower, hand, middle, head = [names.index(k) for k in
        (side+'UpperArm', side+'LowerArm', side+'Hand', side+'MiddleProximal', 'head')]
    pos = np.zeros(world.shape[:2]+(3,))
    for k, parent in enumerate(parents):
        if parent >= 0:
            pos[:, k] = pos[:, parent]+world[:, parent] @ rig['joint_offsets'][k]
    eye_offset, eye_width, lip_height = rig['face_plane']
    eyes = pos[:, head]+world[:, head] @ eye_offset
    corrections = []
    for i, p in enumerate(points):
        keys = ('left_eye', 'right_eye', side+'_hand_9', side+'_wrist', side+'_elbow')
        if not all(k in p for k in keys):
            corrections.append(None)
            continue
        left, right, knuckle, wrist, elbow = (p[k] for k in keys)
        span = np.linalg.norm(left-right)
        if span < 11 or wrist[1] > elbow[1]+.4*span:
            corrections.append(None)
            continue
        relative = (knuckle-(left+right)*.5)/span
        amount = np.clip((3.05-np.linalg.norm(relative))/1.12, 0., 1.)
        if not amount:
            corrections.append(None)
            continue
        target = eyes[i, :2]+relative*[eye_width*.79, lip_height]
        shoulder, joint, end, finger = pos[i, [upper, lower, hand, middle], :2]
        reach = target-(finger-end)-shoulder
        # At the brow, the wrist line is a more reliable height reference
        # than finger length. Near the lips keep anchoring the knuckle.
        level = (wrist[1]-(left[1]+right[1])*.5)/span
        near_eye = np.clip(1.65-abs(level), 0., 1.)
        # Include the radius of the rotating wrist as it clears the temple.
        radius = np.linalg.norm(rig['joint_offsets'][middle])*.38
        clearance = radius*np.clip(1.-level, 0., 1.)
        reach[1] += near_eye*(eyes[i, 1]+level*lip_height-clearance-shoulder[1]-reach[1])
        a, b = joint-shoulder, end-joint
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        direction = np.arctan2(reach[1], reach[0])
        d = np.clip(np.linalg.norm(reach), abs(la-lb)+1.e-6, la+lb)
        def offset(v, length, other, sign):
            angle = np.arccos(np.clip((length**2+d*d-other**2)/(2.*length*d), -1., 1.))
            delta = direction+sign*angle-np.arctan2(v[1], v[0])
            return np.arctan2(np.sin(delta), np.cos(delta))
        sign = np.sign(np.linalg.det([a,b]))
        corrections.append(amount*np.clip([offset(a, la, lb, -sign), offset(b, lb, la, sign)], -.95, .95))
    if not any(x is not None for x in corrections):
        return
    # Away from the face, return to the observed elbow and shoulder directions.
    turns = _sample(corrections, times, .045, np.zeros(2))
    adjusted = [axis('z', turns[:, j]) @ world[:, k] for j, k in enumerate((upper, lower))]
    poses[:, upper] = world[:, parents[upper]].transpose(0, 2, 1) @ adjusted[0]
    poses[:, lower] = adjusted[0].transpose(0, 2, 1) @ adjusted[1]
    poses[:, hand] = adjusted[1].transpose(0, 2, 1) @ world[:, lower] @ poses[:, hand]


def apply_gestures(rows, poses, rig, threshold, counts):
    names, parents = rig['joint_names'], rig['joint_parents']
    times = np.array([r['ptsMs'] for r in rows])/1000.
    details = [r.get('details', {}) for r in rows]
    points = [{p['name']: np.array([p['x'], p['y']]) for p in r['observations'][0]['joints']
               if p['score'] >= threshold} for r in rows]
    faces = [_expression(d['face']) if 'face' in d else None for d in details]
    counts['face'] += sum(x is not None for x in faces)
    counts['softEyes'] += sum(d.get('face',{}).get('eyeDetail',1.)<.16 for d in details)
    expressions = _sample(faces, times, .019, np.zeros(len(EXPRESSIONS)))
    world = poses.copy()
    for i, parent in enumerate(parents):
        if parent >= 0:
            world[:, i] = world[:, parent] @ poses[:, i]

    def axis(name, angles):
        return Rotation.from_euler(name, angles).as_matrix()

    head = names.index('head')
    tilt = []
    for p in points:
        line = p['left_eye']-p['right_eye'] if 'left_eye' in p and 'right_eye' in p else None
        tilt.append(np.arctan2(line[1], line[0]) if line is not None and line[0] >= 6. else None)
    counts['eyeLine'] += sum(t is not None for t in tilt)
    if any(t is not None for t in tilt):
        current = np.arctan2(world[:, head, 1, 0], world[:, head, 0, 0])
        correction = [np.clip(t, -.64, .64)-a if t is not None else None for t, a in zip(tilt, current)]
        delta = _sample(correction, times, .044, 0.)
        world[:, head] = axis('z', delta) @ world[:, head]
        poses[:, head] = world[:, parents[head]].transpose(0, 2, 1) @ world[:, head]

    for side, sign in [('left', 1), ('right', -1)]:
        hand = names.index(side+'Hand')
        lower = world[:, parents[hand]]
        bends, facing, curls = [], [], []
        for i, (p, d) in enumerate(zip(points, details)):
            sample = d.get(side)
            curl = orientation = direction = None
            if sample is not None:
                counts[side+'3D'] += 1
                orientation = sample['facing']
                direction = sample['direction'][:2]
                curl = sample['curls']
            else:
                # A projected winding can resolve the visible side but says little
                # about individual finger joints. Reject tiny and collapsed fans.
                base, index, middle, little = [p.get(f'{side}_hand_{j}') for j in (0, 5, 9, 17)]
                if all(x is not None for x in (base, index, middle, little)):
                    length = np.linalg.norm(middle-base)
                    if length >= 7.:
                        direction = middle-base
                        area = sign*np.linalg.det([index-base, little-base])/length**2
                        if .15 <= abs(area) <= 1.3:
                            counts[side+'2D'] += 1
                            orientation = np.clip(area/.77, -1., 1.)
            bend = None
            if direction is not None:
                forearm = sign*lower[i, :2, 0]
                angle = np.arctan2(np.linalg.det([forearm, direction]), forearm @ direction)
                if abs(angle) < 1.65:
                    bend = np.clip(angle, -.97, .97) - np.arctan2(poses[i, hand, 1, 0], poses[i, hand, 0, 0])
            bends.append(bend)
            facing.append(orientation)
            curls.append(curl)
        if any(v is not None for v in facing):
            # Back of hand at rest. Turn through the thumb edge, keeping quaternion
            # interpolation on the same arc across the palm-facing extreme.
            normal = _sample(facing, times, .042, -1.)
            normal = median_filter(normal, size=3, mode='nearest')
            twist = -sign*np.arccos(np.clip(-normal, -1., 1.))
            poses[:, hand] = axis('z', _sample(bends, times, .038, 0.)) @ poses[:, hand] @ axis('x', twist)
        if side+'IndexProximal' in names and any(v is not None for v in curls):
            flex = np.clip((_sample(curls, times, .032, np.zeros(5))-.42)*1.22, 0., 2.65)
            for j, digit in enumerate(('Thumb', 'Index', 'Middle', 'Ring', 'Little')):
                parts = ('Metacarpal', 'Proximal', 'Distal') if j == 0 else ('Proximal', 'Intermediate', 'Distal')
                for part, fraction in zip(parts, (.31, .49, .25)):
                    key = side+digit+part
                    if key in names:
                        poses[:, names.index(key)] = axis('y', sign*flex[:, j]*fraction)
        if 'face_plane' in rig and side+'MiddleProximal' in names:
            _reach_face(side, points, times, poses, world, rig, axis)
    return expressions
