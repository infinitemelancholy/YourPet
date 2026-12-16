"""Fit anatomical frames to the selected performer's estimated 3D joints."""
import numpy as np
from scipy.spatial.transform import Rotation

from .motion_reference import MAX_ROTATION_BRIDGE_MS


def _unit(v):
    return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-8)


def _axis(name, angle):
    return Rotation.from_euler(name, angle).as_matrix()


def _blend(original, target, weight):
    delta = Rotation.from_matrix(target @ original.transpose(0, 2, 1)).as_rotvec()
    return Rotation.from_rotvec(delta*weight[:, None]).as_matrix() @ original


def _fit_arm(worlds, names, rest, side, chain, trunk, weight):
    """Preserve the elbow plane while fitting the wrist to the new proportions."""
    upper, lower, hand = [names.index(side+k) for k in ('UpperArm', 'LowerArm', 'Hand')]
    shoulder, elbow, wrist = chain
    a, b = elbow-shoulder, wrist-elbow
    reach = wrist-shoulder
    ray = _unit(reach)
    pole = _unit(a-(a*ray).sum(axis=1)[:, None]*ray)
    length = np.linalg.norm(reach, axis=1)
    extension = length/(np.linalg.norm(a, axis=1)+np.linalg.norm(b, axis=1))
    # A bent arm close to the body follows torso scale. At full extension
    # scale by arm length instead, so the elbow can straighten completely.
    torso = np.linalg.norm((trunk[2]+trunk[3]-trunk[0]-trunk[1])*.5, axis=1)
    height = abs(rest[upper, 1]-rest[names.index('hips'), 1])
    u = np.linalg.norm(rest[lower]-rest[upper])
    v = np.linalg.norm(rest[hand]-rest[lower])
    blend = np.clip((extension-.87)/.12, 0., 1.)
    d = np.clip((1.-blend)*length*height/torso+blend*extension*(u+v), abs(u-v)+1.e-6, u+v)
    along = (u*u-v*v+d*d)/(2.*d)
    joint = along[:, None]*ray+np.sqrt(np.maximum(0., u*u-along**2))[:, None]*pole
    for k, child, target in ((upper, lower, joint), (lower, hand, d[:, None]*ray-joint)):
        # Swing in camera space and retain the original wrist flexion.
        start = worlds[:, k] @ _unit(rest[child]-rest[k])
        axis = np.cross(start, target)
        angle = np.arctan2(np.linalg.norm(axis, axis=1), (start*target).sum(axis=1))
        swing = Rotation.from_rotvec(_unit(axis)*(angle*weight)[:, None]).as_matrix()
        worlds[:, k] = swing @ worlds[:, k]
        if k == lower:
            worlds[:, hand] = swing @ worlds[:, hand]


def fit_body(rows, times, worlds, names, smooth, rest):
    """Use the torso as a moving coordinate frame for the arms and knees."""
    body = [r.get('details', {}).get('body', {}) for r in rows]

    def track(key, count=None):
        measured = np.array([key in b and (count is None or len(b[key]) >= count) for b in body])
        i = np.flatnonzero(measured)
        if len(i) < 3:
            return None, None
        data = np.array([body[k][key][:count] for k in i])
        # Filter in metres, before deriving any rotations or normalizing
        # near-straight segments. Unobserved spans fade to the planar pose.
        xyz = np.array([np.interp(times, times[i], v) for v in data.reshape(len(i), -1).T])
        curve = smooth(xyz.T.reshape(len(times), -1, 3), .044)
        if key.endswith('Arm'):
            # Brief self-occlusions often hide only the far elbow. Carry
            # the measured bend through them, within this uninterrupted shot.
            nearest = np.searchsorted(times[i], times)
            prev = i[np.maximum(nearest-1, 0)]
            following = i[np.minimum(nearest, len(i)-1)]
            gap = np.minimum(abs(times-times[prev]), abs(times-times[following]))
            measured = np.clip((.33-gap)/.14, 0., 1.)
        else:
            # Both the leg and the torso supporting its hinge can disappear
            # behind a raised knee. Bridge only bounded gaps in this shot.
            for before, after in zip(i, i[1:]):
                first = before + 1
                if first < after and 1000*(times[after]-times[first]) <= MAX_ROTATION_BRIDGE_MS + 1e-6:
                    measured[first:after] = True
        return curve.transpose(1, 0, 2), smooth(measured.astype(float), .055)

    trunk, seen = track('torso')
    if trunk is None:
        return
    left, right, ls, rs = trunk
    lateral = _unit(left-right)
    down = _unit((left+right)-(ls+rs))
    pelvis = np.arctan2(-lateral[:, 2], lateral[:, 0])
    shoulders = np.arctan2(rs[:, 2]-ls[:, 2], ls[:, 0]-rs[:, 0])
    # Check the two axes against each other, independent of camera yaw.
    # Filtering unit vectors keeps +179 and -179 degrees beside each other.
    difference = shoulders-pelvis
    aligned = np.cos(difference) > 0.
    horizontal = _unit(lateral[:, [0, 2]])
    direction = smooth(horizontal*(aligned*seen)[:, None], .06)
    facing = np.arctan2(-direction[:, 1], direction[:, 0])
    consistent = aligned & ((horizontal*direction).sum(axis=1) > 0.)
    twist = np.clip(np.arctan2(np.sin(difference), np.cos(difference)), -.70, .70)
    local = (_axis('y', -facing) @ down[:, :, None])[:, :, 0]
    pitch = np.arctan2(local[:, 2], local[:, 1])
    tilt = np.arcsin(np.clip(lateral[:, 1], -.45, .45))
    lean = np.arctan2(-local[:, 0], np.hypot(local[:, 1], local[:, 2]))
    torso_weight = seen*smooth(consistent.astype(float), .075)
    # Distribute flexion and axial rotation through the chain. The transforms
    # here are absolute. Conversion back to parent-relative angles follows.
    for bone, bend, turn in (('hips', .54, 0.), ('spine', .88, .33), ('chest', 1., .75),
                             ('upperChest', 1., 1.), ('neck', .76, 1.), ('head', .55, 1.)):
        if bone not in names:
            continue
        k = names.index(bone)
        yaw = facing+turn*twist
        roll = tilt*(1.-turn)+lean*turn
        frame = _axis('y', yaw) @ _axis('z', roll) @ _axis('x', bend*pitch)
        influence = .64 if bone in ('head', 'neck') else .9
        # A frontal roll estimate ceases to constrain yaw in profile.
        influence = 1.-(1.-influence)*np.maximum(np.cos(yaw), 0.)
        worlds[:, k] = _blend(worlds[:, k], frame, influence*torso_weight)

    for side in ('left', 'right'):
        if side+'Shoulder' in names:
            k = names.index(side+'Shoulder')
            worlds[:, k] = _blend(worlds[:, k], _axis('y', facing+twist) @ _axis('z', lean),
                                  torso_weight)
        arm, visible = track(side+'Arm')
        if arm is not None:
            _fit_arm(worlds, names, rest, side, arm, trunk, torso_weight*visible)
        chain, observed = track(side, 3)
        if chain is None:
            continue
        hip, knee, ankle = chain
        thigh, shin = _unit(knee-hip), _unit(ankle-knee)
        # The knee has one flexion axis. Use the measured plane when bent
        # and the pelvic axis near extension where a cross product is noisy.
        normal = np.cross(shin, thigh)
        transverse = lateral - (lateral*thigh).sum(axis=1)[:, None]*thigh
        # At a lateral extension the thigh itself can line up with the hip
        # axis. The trunk then supplies the missing direction of the knee.
        vertical = down - (down*thigh).sum(axis=1)[:, None]*thigh
        side_sign = -1. if side == 'left' else 1.
        axis = _unit(np.where(np.linalg.norm(transverse, axis=1)[:, None] < .10,
                              side_sign*vertical, transverse))
        evidence = np.clip(((normal*axis).sum(axis=1)-.06)/.45, 0., 1.)
        axis = _unit((1.-evidence[:, None])*axis + evidence[:, None]*_unit(normal))
        femur = np.stack((axis, thigh, np.cross(axis, thigh)), axis=2)
        flexion = np.arctan2((normal*axis).sum(axis=1), (thigh*shin).sum(axis=1))
        # When the depth estimate hyperextends a knee, share the discrepancy
        # between both links so the ankle still tracks the measured direction.
        femur = femur @ _axis('x', -.5*np.minimum(flexion, 0.))
        flexion = np.clip(flexion, 0., 2.72)
        tibia = femur @ _axis('x', -flexion)
        # A foreshortened calf can put the heel behind the knee.
        # Keep the bend while the shoe fades to its projected pose.
        depth = np.maximum(abs(thigh[:, 2]), abs(shin[:, 2]))
        weight = torso_weight*np.clip(.28+1.65*depth+.40*abs(facing), 0., 1.)
        for part, frame in (('UpperLeg', femur), ('LowerLeg', tibia)):
            k = names.index(side+part)
            worlds[:, k] = _blend(worlds[:, k], frame, observed*weight)

        shoe_track, shoe_seen = track(side, 5)
        if shoe_track is None:
            continue
        heel, toe = shoe_track[3:]
        foot = _unit(toe-heel)
        outward = np.arctan2(foot[:, 0], foot[:, 2])-facing
        # A rear view can reverse the estimated depth or collapse the
        # heel-to-toe vector. Use its horizontal projection when the
        # direction conflicts with the pelvis or its length collapses.
        limit = .85
        span = np.linalg.norm(toe-heel, axis=1)
        length = max(1.e-8, np.percentile(span, 75))
        x, _, z = ((toe-heel)/np.maximum(span, length)[:, None]).T
        # Linearize sin(yaw) at the current facing, keeping the correction
        # small in profile where horizontal displacement is ambiguous.
        projected = np.clip((x-np.sin(facing))*np.cos(facing), -limit, limit)
        measured = np.clip(np.arctan2(np.sin(outward), np.cos(outward)), -limit, limit)
        # Project the normalized observation onto the pelvis forward axis.
        # This falls off continuously when the sole shortens or tips up.
        trust = np.clip((x*np.sin(facing)+z*np.cos(facing))/np.cos(limit), 0., 1.)
        yaw = facing+measured+(projected-measured)*(1.-trust)**2*(1.+2.*trust)
        toe_pitch = np.arcsin(np.clip(-foot[:, 1], -.86, .86))
        elevation = (ankle-hip)[:, 1]/(np.linalg.norm(knee-hip, axis=1)+np.linalg.norm(ankle-knee, axis=1))
        toe_pitch *= np.clip((.96-elevation)/.30, 0., 1.)
        shoe = _axis('y', yaw) @ _axis('x', toe_pitch)
        k = names.index(side+'Foot')
        worlds[:, k] = _blend(worlds[:, k], shoe, shoe_seen*weight)
