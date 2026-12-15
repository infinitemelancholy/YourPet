"""Ankle-space shoe bounds, toe orientation and support during crossing steps."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter
from scipy.spatial.transform import Rotation


def shared_foot_boxes(rigs):
    """Cover every shoe worn on one leg rig, keeping left and right distinct."""
    joints = [s + b for s in ('left', 'right') for b in ('UpperLeg', 'LowerLeg', 'Foot')]
    legs, boxes = [], []
    for rig in rigs:
        if 'foot_boxes' not in rig:
            raise ValueError('Shared shoe clearance needs measured foot boxes on each outfit')
        indices = [rig['joint_names'].index(j) for j in joints]
        legs.append(rig['joint_rest'][indices] - rig['joint_rest'][0])
        boxes.append(rig['foot_boxes'])
    if not np.allclose(legs, legs[0], atol=1e-5):
        raise ValueError('Outfits with different leg rigs need separate motion solves')
    # Width, toe length and heel offset can peak on different shoes.
    centers, radii = np.stack(boxes).transpose(2, 0, 1, 3)
    low = (centers - radii).min(axis=0)
    high = (centers + radii).max(axis=0)
    return np.stack((low + high, high - low), axis=1) * .5


def broad_foot_axes(world):
    """Turn the toe sideways without rolling the sole onto its outer edge."""
    roll = np.arctan2(-world[:, 0, 1], world[:, 1, 1])
    outward = np.tanh(roll)*.56
    yaw = Rotation.from_euler('y', -outward).as_matrix()
    tilt = Rotation.from_euler('z', .15*outward - roll).as_matrix()
    return yaw @ tilt @ world


def airborne(joints, threshold, hips, scale, dt):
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


def space_steps(worlds, rig, ankles, scale, contact, dt, *, toe_out=True):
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
    # A rear view reverses the screen ordering of an ordinary stance. Work
    # in the pelvis heading throughout the pass, keeping vertical world-up.
    # The tilt of the hips must not tilt the support plane.
    yaw = np.arctan2(-worlds[:, 0, 2, 0], worlds[:, 0, 0, 0])
    heading = Rotation.from_euler('y', yaw).as_matrix()
    local = heading.transpose(0, 2, 1)
    gap = np.einsum('nij,nj->ni', local, shoes[:, 0]-shoes[:, 1])
    # A corner of a turned shoe can project beyond the inscribed ellipsoid.
    # Project the complete shoe box along the same axes as the gap.
    extent = np.einsum('nsij,sj->nsi', np.abs(local[:, None] @ axes), radii).sum(axis=1)
    width, height, depth = extent.T
    near = np.clip((1.08-np.abs(gap[:, 1])/height)/.45, 0., 1.)

    # Group each pass before deciding which foot comes forward. The ankle
    # nearer the bottom of the frame is a depth cue, not a depth measurement.
    # A cropped shot supplies no crossing or support cue. In that case the
    # model's own projected boxes still determine the lateral separation.
    delta = ankles[:, 0]-ankles[:, 1] if ankles is not None else np.zeros((len(worlds), 2))
    crossed = delta[:, 0]*heading[:, 0, 0] < -.035*scale
    span = maximum_filter1d(crossed, size=2*round(.12/dt)+1)
    events, count = label(span)
    lead = np.bincount(events, weights=crossed*delta[:, 1])
    # A lifted, bent leg can already pass a full shoe length in front of
    # the support leg. Reversing that order on landing sweeps one foot
    # through the other between video frames. Keep the measured lead for
    # the whole pass, using projected ankle height only for ambiguous steps.
    lifted = crossed & (np.abs(gap[:, 1]) > height)
    measured = np.bincount(events, weights=lifted*np.sign(gap[:, 2])*np.maximum(0., np.abs(gap[:, 2])-depth))
    order = np.where(np.where(measured != 0., measured, lead) >= 0, 1., -1.)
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
        shift = np.einsum('nij,nj->ni', heading[:, ::2, ::2], correction)
        horizontal = legs[:, :, ::2] + fraction[:, :, None]*shift[:, None, :]
        ratio = np.linalg.norm(horizontal, axis=2)/length
        target = legs.copy()
        target[:, :, ::2] = horizontal/np.maximum(1., ratio/.97)[:, :, None]
        target[:, :, 1] = length*np.sqrt(1.-np.minimum(.97, ratio)**2)
        target[fraction == 0] = legs[fraction == 0]
        return target

    target = project()
    predicted = hips + target + offsets
    separation = np.einsum('nij,nj->ni', local, predicted[:, 0]-predicted[:, 1])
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
