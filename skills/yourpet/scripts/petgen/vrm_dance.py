"""Recover weight transfer and independent joint motion on a continuous frontal shot."""
import numpy as np
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation

from .vrm_footwear import airborne as _airborne, space_steps as _space_steps


def _axis(axis, angle):
    return Rotation.from_euler(axis, angle).as_matrix()


def _support_track(target, feet, contacts, seconds, *, anchor=.19, damping=0.):
    """Solve the horizontal axes together, favouring a stationary planted foot."""
    # Each difference adds a weighted two-point constraint to a tridiagonal system.
    weight = np.minimum(contacts[1:], contacts[:-1]) * (anchor / seconds[:, None])**2
    drag = np.einsum('ns,ns...->n...', weight, np.diff(feet, axis=0))
    # A small cost on root velocity lets a released foot swing without
    # snapping the body back to the reference position in one exposure.
    edge = weight.sum(axis=1) + (damping / seconds)**2
    diagonal = 1 + np.r_[edge, 0.] + np.r_[0., edge]
    bands = np.array([np.r_[0., -edge], diagonal, np.r_[-edge, 0.]])
    rhs = target.copy()
    rhs[:-1] += drag
    rhs[1:] -= drag
    return solve_banded((1, 1), bands, rhs)


def articulate(rows, poses, rig, threshold, *, broad_feet=False):
    """Express the selected dancer's balance in target leg lengths, preserving exposure times."""
    names, parents, rest = rig['joint_names'], rig['joint_parents'], rig['joint_rest']
    times = np.array([r['ptsMs'] for r in rows], float) / 1000
    dt = np.median(np.diff(times)) if len(rows) > 1 else rows[0]['durationMs']/1000
    joints = [{j['name']: j for j in r['observations'][0]['joints']} for r in rows]

    def smooth(values, width=.056):
        return gaussian_filter1d(values, width/dt, axis=0, mode='nearest')

    observed = {}

    def point(name):
        observed[name] = np.array([name in row and row[name]['score'] >= threshold for row in joints])
        valid = np.flatnonzero(observed[name])
        if not valid.size:
            return None
        xy = np.column_stack([np.interp(times, times[valid], [joints[i][name][k] for i in valid])
                              for k in ('x', 'y')])
        return smooth(median_filter(xy, size=(3, 1), mode='nearest'))

    left, right, ls, rs, la, ra = [point(k) for k in
        ('left_hip', 'right_hip', 'left_shoulder', 'right_shoulder', 'left_ankle', 'right_ankle')]
    measured = broad_feet and 'foot_boxes' in rig
    scale = 0.
    if len(rows) >= 3 and all(p is not None for p in (left, right, ls, rs, la, ra)):
        hips, shoulders = (left+right)/2, (ls+rs)/2
        ankles = np.stack((la, ra), axis=1)
        floor = ankles[:, :, 1].max(axis=1)
        height = floor-hips[:, 1]
        scale = np.percentile(height, 88)
    if scale <= 0:
        if measured:
            # The observed thighs can converge while the shins inherit
            # their directions. Keep the soles apart without inventing
            # support, moving the root or modifying the upper body.
            worlds = poses.copy()
            for i, parent in enumerate(parents):
                if parent >= 0:
                    worlds[:, i] = worlds[:, parent] @ worlds[:, i]
            _space_steps(worlds, rig, None, 0., None, dt)
            for i, name in enumerate(names):
                if name.endswith(('UpperLeg', 'LowerLeg', 'Foot')):
                    poses[:, i] = worlds[:, parents[i]].transpose(0, 2, 1) @ worlds[:, i]
        return np.zeros((len(rows), 3))
    feet = [names.index(side+'Foot') for side in ('left', 'right')]
    length = np.mean(rest[feet, 1]-rest[0, 1])
    unit = max(1., np.percentile(np.linalg.norm(ls-rs, axis=1), 85))
    nose, le, re = map(point, ('nose', 'left_ear', 'right_ear'))
    lean = .50*np.tanh(np.arctan2(shoulders[:,0]-hips[:,0], hips[:,1]-shoulders[:,1])/.46)
    hip = .24*np.tanh((left[:,1]-right[:,1])/(.16*unit))
    shoulder = .34*np.tanh((ls[:,1]-rs[:,1])/(.29*unit))
    look = np.zeros_like(lean)
    if nose is not None and le is not None and re is not None:
        look = smooth(np.tanh((nose[:,0]-(le[:,0]+re[:,0])*.5)/(.19*unit)), .082)
    compression = smooth(np.clip((scale-height)/scale, 0, .24))
    # Infer a modest turn from face direction and upper-body displacement.
    twist = smooth(.28*look + .13*np.tanh((lean-shoulder)*3), .085)
    roll = np.arctan2(poses[:, :, 1, 0], poses[:, :, 0, 0])
    for i, parent in enumerate(parents):
        if parent >= 0:
            roll[:,i] += roll[:,parent]
    worlds = _axis('z', roll.ravel()).reshape(poses.shape)
    targets = {
        'hips': (.85*hip+.16*lean, -.34*twist, .45*compression),
        'spine': (1.25*lean-.30*hip, .45*twist, .84*compression),
        'chest': (.90*lean+.30*shoulder, .86*twist, .55*compression),
        'upperChest': (.48*lean+.76*shoulder, twist, .40*compression),
    }
    for name, (z, y, x) in targets.items():
        if name in names:
            worlds[:, names.index(name)] = _axis('z', z) @ _axis('y', y) @ _axis('x', x)
    head = 'neck' if 'neck' in names else 'head'
    tilt = .30*np.tanh((roll[:,names.index(head)]*.65+lean*.23)/.31)
    nod = smooth(np.clip(np.gradient(compression, times)*.052, -.10, .10))
    worlds[:,names.index(head)] = _axis('z', tilt) @ _axis('y', .37*look) @ _axis('x', nod)
    if head != 'head':
        worlds[:,names.index('head')] = _axis('z', tilt*.86) @ _axis('y', .43*look) @ _axis('x', nod*.76)

    for side, sign, ankle in [('left', 1, la), ('right', -1, ra)]:
        def bone(name):
            return names.index(side+name)
        if side+'Shoulder' in names:
            worlds[:,bone('Shoulder')] = _axis('z', shoulder) @ _axis('y', twist)
        upper, lower = bone('UpperArm'), bone('LowerArm')
        # The forearm usually comes towards the camera as the elbow folds.
        fold = .5*(1.-np.cos(roll[:,lower]-roll[:,upper]))
        worlds[:,upper] = worlds[:,upper] @ _axis('y', .25*twist-sign*(.05+.14*fold))
        worlds[:,lower] = worlds[:,lower] @ _axis('y', -sign*(.10+.29*fold))
        wrist = np.unwrap(roll[:,lower])
        delay = np.interp(times-.053, times, wrist)-wrist
        flex = .34*np.tanh(delay/.46)
        palm, finger = point(side+'_hand_0'), point(side+'_hand_9')
        if palm is not None and finger is not None:
            hand = (finger-palm)*sign
            angle = np.arctan2(hand[:,1], hand[:,0])-wrist
            flex += .29*smooth(np.sin(angle)*np.minimum(1.,np.linalg.norm(hand, axis=1)/(.16*unit)))
        worlds[:,bone('Hand')] = worlds[:,lower] @ _axis('z', flex)

        lift = np.clip((floor-ankle[:,1])/scale, 0, .45)
        bend = smooth(np.sqrt(.95*compression+.62*lift))
        for name, ratio in [('UpperLeg', .85), ('LowerLeg', -1.07)]:
            i = bone(name)
            worlds[:,i] = worlds[:,i] @ _axis('x', ratio*bend)
    from .vrm_body import fit_body
    fit_body(rows, times, worlds, names, smooth, rest)
    # A monocular depth estimate may point a planted foot inward even
    # when the heel and toes are clearly separated in the photograph.
    # Reproject the forward vector and take a damped yaw step. Its
    # derivative (z) vanishes for a side-on or downward-pointing foot.
    for side, k in zip(('left', 'right'), feet):
        target = np.zeros(len(rows))
        confidence = np.zeros(len(rows))
        for i, row in enumerate(joints):
            heel = row.get(side+'_heel')
            if not heel or heel['score'] < threshold:
                continue
            toes = [row[name] for name in (side+'_big_toe', side+'_small_toe')
                    if name in row and row[name]['score'] >= threshold]
            if toes:
                target[i] = (np.mean([t['x'] for t in toes])-heel['x'])/(.26*scale)
                confidence[i] = min(heel['score'], max(t['score'] for t in toes))
        if confidence.any():
            x, _, z = worlds[:, k, :, 2].T
            delta = (np.clip(target, -1., 1.)-x)*z/(z*z+.25)
            yaw = smooth(confidence*np.clip(delta, -.9, .9), .065)
            worlds[:, k] = _axis('y', yaw) @ worlds[:, k]
    speed = np.linalg.norm(np.gradient(ankles, times, axis=0), axis=2)/scale
    contact = np.exp(-((floor[:,None]-ankles[:,:,1])/(.067*scale))**2-(speed/.53)**2)
    if measured:
        sole_offsets = _space_steps(worlds, rig, ankles, scale, contact, dt)
    # Preserve untracked descendants in their parent's local frame.
    positions = np.zeros((len(rows), len(names), 3))
    for i, parent in enumerate(parents):
        if parent < 0:
            poses[:,i] = worlds[:,i]
            continue
        if names[i] not in targets and not names[i].endswith(
                ('head', 'neck', 'Shoulder', 'UpperArm', 'LowerArm', 'Hand', 'UpperLeg', 'LowerLeg', 'Foot')):
            worlds[:,i] = worlds[:,parent] @ poses[:,i]
        poses[:,i] = worlds[:,parent].transpose(0, 2, 1) @ worlds[:,i]
        positions[:,i] = positions[:,parent] + worlds[:,parent] @ rig['joint_offsets'][i]

    foot = positions[:,feet]
    target = (hips[:,0]-smooth(ankles[:,:,0].mean(axis=1), .38)) * length/scale
    if measured:
        sole = foot + sole_offsets
        centres, radii = rig['foot_boxes'].transpose(1, 0, 2)
        ground = (rest[feet, 1]-rest[0, 1]+centres[:, 1]+radii[:, 1]).max()
        flight = _airborne(joints, threshold, hips[:, 1], scale, dt)
        sink = ground-sole[:, :, 1].max(axis=1)-length*flight
        clearance = sole[:,:,1].max(axis=1, keepdims=True) - sole[:,:,1]
        # Interpolated ankle positions help reconstruct a pose but cannot
        # establish support. Ease changes in confidence only at observed feet.
        tracked = np.column_stack((observed['left_ankle'], observed['right_ankle']))
        support = contact * np.exp(-(clearance/(.10*length))**2) * tracked
        support = smooth(support) * tracked * (flight[:, None] == 0.)
        # A frontal recording gives no absolute depth. Centre the depth
        # correction on zero and limit it relative to this rig's leg length.
        goal = np.column_stack((target, np.zeros_like(target)))
        travel = _support_track(goal, sole[:,:,::2], support, np.diff(times),
                                anchor=.32, damping=.065)
        limit = length * np.array([.34, .115])
        x, z = (limit * np.tanh(smooth(travel, .065)/limit)).T
        return np.column_stack((x, smooth(sink,.039), z))
    sink = np.clip(length-foot[:,:,1].max(axis=1), -.08*length, .22*length)
    travel = _support_track(target, foot[:,:,0], contact, np.diff(times))
    shift = .34*length*np.tanh(travel/(.34*length))
    return np.column_stack((smooth(shift,.036), smooth(sink,.039), np.zeros(len(rows))))
