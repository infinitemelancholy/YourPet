"""Transfer the selected performer's expression, head roll and hand articulation per shot."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation


PRESETS = ('blinkLeft', 'blinkRight', 'aa', 'happy', 'surprised', 'lookLeft', 'lookRight', 'lookUp', 'lookDown')
DETAILS = tuple(feature+side for feature in (
    'browDown', 'browOuterUp', 'eyeSquint', 'eyeWide', 'mouthSmile', 'mouthFrown',
    'mouthUpperUp', 'mouthStretch', 'mouthPress', 'cheekSquint', 'noseSneer', 'jaw',
    'mouthLowerDown', 'mouthDimple') for side in ('Left', 'Right')) + (
    'browInnerUp', 'mouthPucker', 'mouthFunnel', 'cheekPuff', 'jawForward')
EXPRESSIONS = PRESETS + DETAILS


def _expression(face):
    # Treat lids independently. Small changes near the open-eye baseline are tracker noise.
    ratios = np.array([face['apertureLeft'], face['apertureRight']])
    # A half-open lid can score as a full blink on a tilted face.
    # Preserve measured aperture when the expression estimate disagrees.
    lids = np.clip((.27-ratios)/.19, 0., 1.)
    blink = np.array([face['eyeBlinkLeft'], face['eyeBlinkRight']])
    lids += np.clip((blink-.32)/.36-lids, 0., .075)
    lids = np.minimum(lids, 1.)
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


def _finger_angles(p, sign):
    """Absolute directions of the three links of each digit in the palm plane."""
    forward = p[9]-p[0]
    across = p[5]-p[17]
    forward = forward / max(np.linalg.norm(forward), 1.e-9)
    across = across - forward*(forward @ across)
    width = np.linalg.norm(across)
    if width < 1.e-6:
        return None
    across /= width
    links = np.diff(p[1:].reshape(5, 4, -1), axis=1)
    lengths = np.linalg.norm(links, axis=2)
    if lengths.min() < 1.e-6:
        return None
    links /= lengths[:, :, None]
    x, y = links @ forward, links @ across
    turns = np.arccos(np.clip((links[:, 1:]*links[:, :-1]).sum(axis=2), -1., 1.))
    # The thumb crosses the palm. The other digits fan at the knuckles,
    # then flex in their own planes, even when a fingertip points backwards.
    angles = np.zeros((5, 3, 2))
    angles[0, :, 0] = np.clip(np.arctan2(y[0], x[0]), [-.55, -1.1, -1.55], [1.2, .96, .85])
    if p.shape[1] == 3:
        # The observed palm normal points out of the palm on the thumb side.
        # Coordinates follow the unmirrored image (+Y down, +Z away).
        z = links @ (-sign*np.cross(forward, across))
        angles[0, :, 1] = np.clip(np.arcsin(np.clip(z[0], -1., 1.)), -.32, 1.1)
        knuckle = np.clip(np.arcsin(np.clip(z[1:, 0], -1., 1.)), -.15, 1.35)
    else:
        # Only use the projected bend of a visible chain. Foreshortening
        # alone gives no evidence that the fingers are closed.
        knuckle = np.zeros(4)
    bends = np.column_stack((knuckle, turns[1:]))
    strength = np.clip((bends.sum(axis=1)-.42)/.84, 0., 1.)
    bends = np.minimum(bends, [1.35, 1.83, 1.28])*strength[:, None]
    angles[1:, :, 1] = np.minimum(np.cumsum(bends, axis=1), 3.76)
    # Projecting a folded finger onto the palm makes its azimuth unstable.
    spread = np.arctan2(y[1:, :2].sum(axis=1), x[1:, :2].sum(axis=1))
    angles[1:, :, 0] = (np.clip(spread, -.52, .52)*np.clip(1.5-strength*1.5, 0., 1.))[:, None]
    # When the thumb reaches across a folded finger, keep it on the
    # palm-facing side of the knuckles. A raised thumb or an extended
    # open hand should retain the measured angle instead.
    reach = np.clip(-angles[0, 2, 0]/1.12, 0., 1.)
    opposition = reach*np.clip((bends[0].sum()-1.25)/1.35, 0., 1.)
    if opposition:
        angles[0, :, 1] = np.maximum(angles[0, :, 1], opposition*np.array([1.03, .84, .10]))
    return angles


def _articulate_fingers(side, sign, angles, times, poses, rig, axis):
    names = rig['joint_names']
    offsets = rig['joint_offsets']
    for j, digit in enumerate(('Thumb', 'Index', 'Middle', 'Ring', 'Little')):
        parts = ('Metacarpal', 'Proximal', 'Distal') if j == 0 else ('Proximal', 'Intermediate', 'Distal')
        chain = [names.index(side+digit+part) for part in parts if side+digit+part in names]
        if len(chain) != 3:
            continue
        # Preserve the model's existing fan when the observation fades out.
        dx, dy, _ = offsets[chain[1]]
        rest = np.arctan2(dy, sign*dx)
        curve = _sample([a[j] if a is not None else None for a in angles], times, .032,
                        np.tile([rest, 0.], (3, 1)))
        previous = np.eye(3)
        for bone, (spread, bend) in zip(chain, curve.transpose(1, 2, 0)):
            rotation = axis('z', sign*spread) @ axis('y', -sign*bend) @ axis('z', -sign*rest)
            poses[:, bone] = previous @ rotation
            previous = rotation.transpose(0, 2, 1)


def _reach_hands(side, points, times, poses, world, rig, axis, pos, wrist_targets, heights):
    """Keep gestures relative to the face and shoulders, retaining both link lengths."""
    names, parents = rig['joint_names'], rig['joint_parents']
    upper, lower, hand, middle, head = [names.index(k) for k in
        (side+'UpperArm', side+'LowerArm', side+'Hand', side+'MiddleProximal', 'head')]
    eye_offset, eye_width, lip_height = rig['face_plane']
    eyes = pos[:, head]+world[:, head] @ eye_offset
    corrections = []
    paired = np.zeros((len(points), 2))
    for i, p in enumerate(points):
        shoulder, joint, end, finger = pos[i, [upper, lower, hand, middle], :2]
        if wrist_targets[i] is not None:
            amount, target = wrist_targets[i]
            reach = target[side]-shoulder
        else:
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
            # A link pointing down the optical axis has no in-plane direction.
            if length == 0.:
                return 0.
            angle = np.arccos(np.clip((length**2+d*d-other**2)/(2.*length*d), -1., 1.))
            delta = direction+sign*angle-np.arctan2(v[1], v[0])
            return np.arctan2(np.sin(delta), np.cos(delta))
        sign = np.sign(np.linalg.det([a,b]))
        correction = amount*np.clip([offset(a, la, lb, -sign), offset(b, lb, la, sign)], -.95, .95)
        if wrist_targets[i] is not None:
            paired[i] = correction
            corrections.append(np.zeros(2))
        else:
            corrections.append(correction)
    # Away from the face, return to the observed elbow and shoulder directions.
    turns = _sample(corrections, times, .045, np.zeros(2))
    # Separated wrists are an observed release. Do not bridge a crossing
    # through the next frames as if a hand had gone out of view.
    if np.any(paired):
        turns = turns+_sample(paired, times, .025, np.zeros(2))
    adjusted = [axis('z', turns[:, j]) @ world[:, k] for j, k in enumerate((upper, lower))]
    parent = world[:, parents[upper]]
    if any(t is not None and t > -.4 for t in heights):
        level = _sample(heights, times, .027, -.4)
        weight = np.clip((level+.4)/.27, 0., 1.)
        shoulder = pos[:, parents[upper]] + parent @ rig['joint_offsets'][upper]
        # Keep the measured vertical reach when the palm is hidden. Share
        # the change between both rigid links by their vertical leverage.
        target = eyes[:, 1]-np.clip(level, -.4, 1.)*eye_width-shoulder[:, 1]
        links = np.stack([frame @ rig['joint_offsets'][j]
                          for frame, j in zip(adjusted, (lower, hand))], axis=1)
        goal = (1.-weight)*links[:, :, 1].sum(axis=1)+weight*target
        for _ in range(4):
            delta = goal-links[:, :, 1].sum(axis=1)
            gradient = np.cross(links, [0., 1., 0.])
            scale = (gradient**2).sum(axis=(1, 2))+(.15*eye_width)**2
            step = gradient*(delta/scale)[:, None, None]
            for j in range(2):
                change = Rotation.from_rotvec(step[:, j]).as_matrix()
                links[:, j] = (change @ links[:, j, :, None])[:, :, 0]
                adjusted[j] = change @ adjusted[j]
    elif not any(x is not None for x in corrections):
        return
    poses[:, upper] = parent.transpose(0, 2, 1) @ adjusted[0]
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
    # Smoothing can reopen both eyes on the only closed frame of a blink.
    # A high expression score alone also occurs during a downward gaze.
    # Require both measured apertures to reach the closed end of the curve.
    for i, detail in enumerate(details):
        face = detail.get('face')
        if (face and face.get('eyeDetail', 1.) >= .16
                and max(face['apertureLeft'], face['apertureRight']) <= .11
                and min(face['eyeBlinkLeft'], face['eyeBlinkRight']) >= .32):
            expressions[i, :2] = 1.
    world = poses.copy()
    for i, parent in enumerate(parents):
        if parent >= 0:
            world[:, i] = world[:, parent] @ poses[:, i]

    def axis(name, angles):
        return Rotation.from_euler(name, angles).as_matrix()

    head = names.index('head')
    # With a side view the ears converge while the nose remains in
    # front of them. Their two projected spans give a signed bearing
    # even if the shoulders turn away from the face mid-stride.
    turns = []
    for p, frame in zip(points, world[:, head], strict=True):
        if not all(k in p for k in ('nose', 'left_ear', 'right_ear')):
            turns.append(None)
            continue
        left, right = p['left_ear'], p['right_ear']
        across = np.array([frame[1, 1], -frame[0, 1]])
        # The forward extent runs from the ear line to the tip of the
        # nose. Scale it to the width of the head under weak perspective.
        x = 1.3*across.dot(p['nose']-.5*(left+right))
        z = across.dot(left-right)
        length = np.hypot(x, z)
        if length < 6.:
            turns.append(None)
            continue
        front, depth = frame[0, 2], frame[2, 2]
        error = np.arctan2(x*depth-z*front, z*depth+x*front)
        # An inferred nose on the hidden side must not unwind a full
        # turn. Fade out behind the ears and near a vertical face axis.
        seen = np.clip(1.+2.*min(depth,z/length), 0., 1.)
        trust = seen*np.clip(frame[1, 1], 0., 1.)*max(0., np.cos(error))
        turns.append(np.clip(error, -.8, .8)*trust)
    yaw_measured = any(t is not None for t in turns)
    if yaw_measured:
        correction = _sample(turns, times, .055, 0.)
        # Smoothing may leak a neighbouring frontal estimate into a rear view.
        correction *= np.clip(1.+2.*world[:, head, 2, 2], 0., 1.)
        world[:, head] = axis('y', correction) @ world[:, head]

    # A detector can report a frontal eye pair through a turn. On the
    # back of the head the projected horizontal axis has reversed, so
    # treating its angle as roll would turn an upright head upside down.
    basis = world[:, head]
    facing = np.minimum(basis[:, 0, 0], basis[:, 2, 2])
    tilt = []
    for p, front in zip(points, facing, strict=True):
        line = p['left_eye']-p['right_eye'] if 'left_eye' in p and 'right_eye' in p else None
        tilt.append(np.arctan2(line[1], line[0]) if front > 0 and line is not None and line[0] >= 6. else None)
    eye_lines = sum(t is not None for t in tilt)
    counts['eyeLine'] += eye_lines
    if eye_lines:
        current = np.arctan2(basis[:, 1, 0], basis[:, 0, 0])
        correction = [np.clip(t, -.64, .64)-a if t is not None else None for t, a in zip(tilt, current)]
        delta = _sample(correction, times, .044, 0.)
        # Fade the smoothed correction as the eye line foreshortens.
        # Interpolation across missing landmarks must respect the same turn.
        delta *= np.clip(2.*facing, 0., 1.)
        world[:, head] = axis('z', delta) @ world[:, head]
    if yaw_measured or eye_lines:
        poses[:, head] = world[:, parents[head]].transpose(0, 2, 1) @ world[:, head]

    if 'face_plane' in rig:
        pos = np.zeros(world.shape[:2]+(3,))
        for k, parent in enumerate(parents):
            if parent >= 0:
                pos[:, k] = pos[:, parent]+world[:, parent] @ rig['joint_offsets'][k]
        wrist_targets = [None]*len(points)
        arms = [names.index(s+'UpperArm') for s in ('left', 'right')]
        keys = ('left_shoulder', 'right_shoulder', 'left_wrist', 'right_wrist')
        cropped = not any('left_ankle' in p or 'right_ankle' in p for p in points)
        for i, p in enumerate(points):
            if not all(k in p for k in keys):
                continue
            ls, rs, lw, rw = (p[k] for k in keys)
            span = ls-rs
            width = np.linalg.norm(span)
            if width == 0.:
                continue
            amount = (rw-lw) @ span/(.2*width**2)
            if cropped:
                # Without leg support the motion has only the projected
                # arm angles. Anchor both wrists in the shoulder frame,
                # retaining the knuckle anchor for reaches up to the face.
                below = min(lw[1]-ls[1], rw[1]-rs[1])
                amount = max(amount, below/(.3*width))
            if amount <= 0.:
                continue
            a, b = pos[i, arms, :2]
            ratio = np.linalg.norm(a-b)/width
            center = .5*(a+b)-ratio*.5*(ls+rs)
            wrist_targets[i] = min(1., amount), dict(left=center+ratio*lw, right=center+ratio*rw)
    for side, sign in [('left', 1), ('right', -1)]:
        hand = names.index(side+'Hand')
        lower = world[:, parents[hand]]
        bends, facing, fingers = [], [], []
        for i, (p, d) in enumerate(zip(points, details)):
            sample = d.get(side)
            landmarks = orientation = direction = None
            if sample is not None:
                counts[side+'3D'] += 1
                orientation = sample['facing']
                direction = sample['direction'][:2]
                landmarks = sample.get('landmarks')
            else:
                # Reject tiny and collapsed fans.
                base, index, middle, little = [p.get(f'{side}_hand_{j}') for j in (0, 5, 9, 17)]
                if all(x is not None for x in (base, index, middle, little)):
                    length = np.linalg.norm(middle-base)
                    if length >= 7.:
                        direction = middle-base
                        area = sign*np.linalg.det([index-base, little-base])/length**2
                        if .15 <= abs(area) <= 1.3:
                            counts[side+'2D'] += 1
                            orientation = np.clip(area/.77, -1., 1.)
                            chain = [p.get(f'{side}_hand_{j}') for j in range(21)]
                            if all(q is not None for q in chain):
                                landmarks = np.asarray(chain)
            bend = None
            if direction is not None:
                forearm = sign*lower[i, :2, 0]
                angle = np.arctan2(np.linalg.det([forearm, direction]), forearm @ direction)
                if abs(angle) < 1.65:
                    bend = np.clip(angle, -.97, .97) - np.arctan2(poses[i, hand, 1, 0], poses[i, hand, 0, 0])
            bends.append(bend)
            facing.append(orientation)
            angles = _finger_angles(landmarks, sign) if landmarks is not None else None
            if angles is not None:
                counts[side+'Fingers'+str(landmarks.shape[1])+'D'] += 1
            fingers.append(angles)
        if any(v is not None for v in facing):
            # Back of hand at rest. Turn through the thumb edge, keeping quaternion
            # interpolation on the same arc across the palm-facing extreme.
            normal = _sample(facing, times, .042, -1.)
            normal = median_filter(normal, size=3, mode='nearest')
            twist = -sign*np.arccos(np.clip(-normal, -1., 1.))
            poses[:, hand] = axis('z', _sample(bends, times, .038, 0.)) @ poses[:, hand] @ axis('x', twist)
        if side+'IndexProximal' in names and any(a is not None for a in fingers):
            _articulate_fingers(side, sign, fingers, times, poses, rig, axis)
        # A short, fingerless arm needs the clavicle just as much as a
        # detailed hand. Counter-rotate the upper arm to keep its world aim.
        heights = []
        keys = ('left_eye', 'right_eye', side+'_shoulder', side+'_wrist')
        for p in points:
            level = None
            if all(k in p for k in keys):
                left, right, shoulder, wrist = (p[k][1] for k in keys)
                eye = .5*(left+right)
                if shoulder > eye:
                    level = (eye-wrist)/(shoulder-eye)
            heights.append(level)
        detailed = 'face_plane' in rig and side+'MiddleProximal' in names
        upper = parents[parents[hand]]
        pivot = parents[upper]
        if names[upper] == side+'UpperArm' and names[pivot] == side+'Shoulder' and any(
                t is not None and t > -.28 for t in heights):
            offsets = rig['joint_offsets']
            length = np.linalg.norm(offsets[parents[hand]]) + np.linalg.norm(offsets[hand])
            # A broad body can have a clavicle as long as the upper arm.
            # Bound the socket travel by a fraction of the arm's reach.
            amount = _sample([None if t is None else np.clip(t+.28, 0., .62)
                              for t in heights], times, .052, 0.)
            radius = np.linalg.norm(offsets[upper])
            if radius > .27*length:
                amount *= .27*length/radius
            swing = axis('z', -sign*amount) @ axis('y', -sign*.65*amount)
            poses[:, pivot] = poses[:, pivot] @ swing
            world[:, pivot] = world[:, pivot] @ swing
            poses[:, upper] = world[:, pivot].transpose(0, 2, 1) @ world[:, upper]
        if detailed:
            _reach_hands(side, points, times, poses, world, rig, axis, pos, wrist_targets, heights)
    return expressions
