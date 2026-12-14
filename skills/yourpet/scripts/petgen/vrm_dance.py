"""Recover weight transfer and independent joint motion on a continuous frontal shot."""
import numpy as np
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter
from scipy.spatial.transform import Rotation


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


def broad_foot_axes(world):
    """Turn the toe sideways without rolling the sole onto its outer edge."""
    roll = np.arctan2(-world[:, 0, 1], world[:, 1, 1])
    outward = np.tanh(roll)*.56
    return _axis('y', -outward) @ _axis('z', .15*outward - roll) @ world


def _airborne(joints, threshold, hips, scale, dt):
    """Estimate two-foot clearance between nearby landings in a continuous shot."""
    toes = np.full((len(joints), 2), np.nan)
    for i, row in enumerate(joints):
        for j, side in enumerate(('left', 'right')):
            toes[i, j] = max((row[k]['y'] for k in (side+'_big_toe', side+'_small_toe')
                              if k in row and row[k]['score'] >= threshold), default=np.nan)
    visible = np.isfinite(toes).all(axis=1)
    # The lower foot describes support. A kick, a step or a missing toe
    # cannot establish that both feet have left the ground.
    floor = np.where(visible, toes.max(axis=1), -np.inf)
    radius = round(.25/dt)
    def baseline(track):
        bounds = [maximum_filter1d(track, 2*radius+1, origin=offset, mode='nearest')
                  for offset in (-radius, radius)]
        return np.minimum(*bounds)

    lift = np.subtract(baseline(floor), floor, out=np.zeros(len(joints)), where=visible)
    lift = median_filter(lift, size=3, mode='nearest')
    ascent = baseline(hips)-hips
    weight = np.clip((np.minimum(ascent, lift)/scale-.04)/.04, 0., 1.)
    return np.where(visible, weight*lift/scale, 0.)


def _space_steps(worlds, rig, ankles, scale, contact, dt, *, toe_out=True):
    """Separate adjacent shoes and return each ankle-to-sole offset in world axes."""
    from scipy.ndimage import label

    names, rest = rig['joint_names'], rig['joint_rest']
    upper, lower, feet = [[names.index(s+k) for s in ('left', 'right')]
                          for k in ('UpperLeg', 'LowerLeg', 'Foot')]
    hips = (worlds[:, 0] @ (rest[upper]-rest[0]).T).transpose(0, 2, 1)
    legs = sum(np.einsum('nsij,sj->nsi', worlds[:, a], rest[b]-rest[a])
               for a, b in [(upper, lower), (lower, feet)])
    # Project the two measured footprints after the final toe-out rotation.
    axes = worlds[:, feet]
    if toe_out:
        axes = broad_foot_axes(axes.reshape(-1, 3, 3)).reshape(axes.shape)
    centres, radii = rig['foot_boxes'].transpose(1, 0, 2)
    offsets = np.einsum('nsij,sj->nsi', axes, centres)
    shoes = hips + legs + offsets
    gap = shoes[:, 0] - shoes[:, 1]
    # A corner of a turned shoe can project beyond the inscribed ellipsoid.
    # Project the entire local box along each world axis.
    extent = np.einsum('nsij,sj->nsi', np.abs(axes), radii).sum(axis=1)
    width, height, depth = extent.T
    near = np.clip((1.08-np.abs(gap[:, 1])/height)/.45, 0., 1.)

    # Group each pass before deciding which foot comes forward. The ankle
    # nearer the bottom of the frame is a depth cue, not a depth measurement.
    # A cropped shot supplies no crossing or support cue. In that case the
    # model's own projected boxes still determine the lateral separation.
    delta = ankles[:, 0]-ankles[:, 1] if ankles is not None else np.zeros((len(worlds), 2))
    crossed = delta[:, 0] < -.035*scale
    span = maximum_filter1d(crossed, size=2*round(.12/dt)+1)
    events, count = label(span)
    lead = np.bincount(events, weights=crossed*delta[:, 1])
    order = np.where(lead >= 0, 1., -1.)
    order[0] = 0.
    # A wide stance may only bring the toes together during a crossing.
    # Size each step from the closest approach reached by this character.
    reach = np.zeros(count+1)
    np.maximum.at(reach, events, np.clip(1.-(np.maximum(gap[:, 0], 0.)/width)**2, 0., 1.))
    advance = gaussian_filter1d((order*np.sqrt(reach))[events], .082/dt, mode='nearest')
    passing = gaussian_filter1d(crossed.astype(float), .065/dt, mode='nearest').clip(0, .76)/.76
    sideways = np.maximum(0., 1.04*width-gap[:, 0])
    forward = advance*np.maximum(0., 1.06*depth-np.sign(advance)*gap[:, 2])
    correction = np.column_stack((sideways, forward))*near[:, None]
    # Anticipate a short approach before smoothing. A plain average can
    # shrink the clearance exactly when the feet are closest.
    spread = 2*round(.042/dt)+1
    correction = (maximum_filter1d(correction.clip(min=0), spread, axis=0)
                  - maximum_filter1d((-correction).clip(min=0), spread, axis=0))
    correction[:, 0] *= 1.-passing
    correction = gaussian_filter1d(correction, .037/dt, axis=0, mode='nearest')

    # Leave more of the adjustment to the free foot. Rotate the whole bent
    # chain so neither segment changes length and the sole keeps its heading.
    bias = contact[:, 1]-contact[:, 0] if contact is not None else np.zeros(len(worlds))
    share = .5+.27*gaussian_filter1d(bias, .071/dt, mode='nearest')
    length = np.maximum(np.linalg.norm(legs, axis=2), 1e-9)
    # Fade out near horizontal kicks so an already extended leg stays put.
    fraction = np.clip((legs[:, :, 1]/length-.28)/.45, 0., 1.)*np.column_stack((share, share-1))
    # Rotating a bent leg also changes ankle height. Check clearance
    # *after* this rotation, as a pass can bring both soles level.
    def project():
        horizontal = legs[:, :, ::2] + fraction[:, :, None]*correction[:, None, :]
        ratio = np.linalg.norm(horizontal, axis=2)/length
        target = legs.copy()
        target[:, :, ::2] = horizontal/np.maximum(1., ratio/.97)[:, :, None]
        target[:, :, 1] = length*np.sqrt(1.-np.minimum(.97, ratio)**2)
        target[fraction == 0] = legs[fraction == 0]
        return target

    target = project()
    predicted = hips + target + offsets
    separation = predicted[:, 0]-predicted[:, 1]
    remaining = 1.04*extent - np.abs(separation)
    # A separated pair on the opposite side of a crossing still collides
    # between samples. Preserve the lead while their heights and lateral
    # footprints overlap, including a one-sample reversal in depth.
    crossing = (passing > .5) & (advance != 0.)
    remaining[crossing, 2] = (1.04*extent[crossing, 2]
                              - np.sign(advance[crossing])*separation[crossing, 2])
    mobility = fraction[:, 0]-fraction[:, 1]
    active = (remaining.min(axis=1) > 0.) & (mobility > 0.)
    if active.any():
        frames = np.flatnonzero(active)
        # Keep the same leading foot for the whole crossing. Switching
        # sides between samples would send the shoes through one another.
        across = crossing[frames]
        axis = np.where(across, 1, remaining[frames, ::2].argmin(axis=1))
        direction = np.where(across, np.sign(advance[frames]),
                             np.where(separation[frames, 2*axis] < 0., -1., 1.))
        amount = direction*1.04*extent[frames, 2*axis]-separation[frames, 2*axis]
        shift = np.zeros_like(correction)
        shift[frames, axis] = amount/np.maximum(.7, mobility[frames])
        window = 2*round(.032/dt)+1
        margin = (maximum_filter1d(shift.clip(min=0), window, axis=0)
                  - maximum_filter1d((-shift).clip(min=0), window, axis=0))
        eased = gaussian_filter1d(margin, .029/dt, axis=0, mode='nearest')
        correction += np.where(np.abs(shift) > np.abs(eased), shift, eased)
        target = project()
    axis = np.cross(legs, target)
    sine = np.linalg.norm(axis, axis=2)
    angle = np.arctan2(sine, (legs*target).sum(axis=2))
    turns = axis*(angle/np.maximum(sine, 1e-12))[:, :, None]
    swing = Rotation.from_rotvec(turns.reshape(-1, 3)).as_matrix().reshape(len(legs), 2, 3, 3)
    worlds[:, upper] = swing @ worlds[:, upper]
    worlds[:, lower] = swing @ worlds[:, lower]
    # Preserve the centre of support in XZ. The lowest point in Y can
    # move from heel to toe as the foot pitches.
    soles = offsets + axes[:, :, :, 1] * radii[:, 1, None]
    soles[:, :, 1] = offsets[:, :, 1] + (np.abs(axes[:, :, 1])*radii).sum(axis=2)
    return soles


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
