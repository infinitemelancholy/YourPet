"""Derive the joint chain from the person before fitting the garment panels."""

import numpy as np


NECK_INSET = .005


def check_landmarks(chin, hem, hair):
    if not (.21 <= chin <= .47 and chin + .16 <= hem <= .99 and .15 <= hair <= 1.):
        raise ValueError('Check the normalized chin, garment hem and hair-tip landmarks')


def check_compact(shoulder, base, reach):
    if not (.12 <= shoulder < base - .12 and .48 <= base <= .96 and .08 <= reach <= .62):
        raise ValueError('Check the compact shoulder, body base and shoulder-to-tip length')


def humanoid_skeleton(chin, standing=None):
    """Fit a bilateral rest pose. The photographed stance is not a bind pose."""
    center = 500.
    jaw = 1000*chin
    body = 1000-jaw
    shoulder = jaw+25.
    hip = shoulder+(1000.-shoulder)*.365
    ankle = 925.
    knee = (hip+ankle)/2
    reach = min(270., (hip-shoulder)*1.16)
    elbow = .49
    arm_x, leg_x = 82., 39.
    spread = 0.
    if standing:
        points = standing['points']
        scale = body/(1.-standing['original'])

        def level(name, sides=('left', 'right')):
            y = sum(points[side+'_'+name][1] for side in sides)/len(sides)
            return 1000.-scale*(1.-y)

        def span(name):
            return .5*scale*abs(points['left_'+name][0]-points['right_'+name][0])

        # Work in chin-to-sole units so stylizing the head does not shorten
        # just the shins. A lifted foot or bent arm must not enter the pose.
        hip = np.clip(level('hip'), jaw+.32*body, jaw+.46*body)
        support = standing.get('supportSides', ('left', 'right'))
        ankle = np.clip(level('ankle', support), 1000.-.15*body, 1000.-.075*body)
        leg_x = np.clip(span('hip'), .05*body, .081*body)
        knee = .5*(hip+ankle)
        if all(side+'_knee' in points for side in support):
            knee = np.clip(level('knee', support), hip+.42*(ankle-hip), hip+.58*(ankle-hip))
        if {'left_shoulder','right_shoulder'} <= points.keys():
            shoulder = np.clip(level('shoulder'), jaw+.025*body, jaw+.064*body)
            arm_x = np.clip(span('shoulder'), .098*body, .16*body)
        arms, offsets = [], []
        for side in ('left_', 'right_'):
            keys = [side+key for key in ('shoulder', 'elbow', 'wrist')]
            if all(key in points for key in keys):
                line = np.array([points[key] for key in keys])
                arms.append(np.linalg.norm(np.diff(line, axis=0), axis=1)*scale)
                offsets.append(abs(line[-1,0]-line[0,0])*scale)
        if arms:
            upper, lower = np.mean(arms, axis=0)
            reach = np.clip(upper+lower, .28*body, .41*body)
            elbow = np.clip(upper/reach, .43, .56)
            spread = min(np.mean(offsets), .22*reach)
            reach = np.sqrt(reach**2-spread**2)

    trunk = hip-shoulder
    shin = ankle-knee
    joints = dict(hips=[center, hip, 0.], spine=[center, hip-.38*trunk, .035*trunk],
                  chest=[center, shoulder+.28*trunk, -.023*trunk],
                  upperChest=[center, shoulder+.05*trunk, -.034*trunk],
                  neck=[center, jaw-1000*NECK_INSET, -.025*jaw], head=[center, .80*jaw, -.035*jaw])
    for side,sign in (('right',-1),('left',1)):
        leg = center + sign*leg_x
        arm = center + sign*arm_x
        joints[side+'UpperLeg'] = [leg,hip,0.]
        joints[side+'LowerLeg'] = [leg,knee,.035*shin]
        joints[side+'Foot'] = [leg,ankle,-.026*shin]
        joints[side+'Toes'] = [leg,1000.-.29*(1000.-ankle),.235*shin]
        joints[side+'Shoulder'] = [center+sign*.29*arm_x, shoulder-.022*trunk, 0.]
        joints[side+'UpperArm'] = [arm,shoulder,.08*reach]
        joints[side+'LowerArm'] = [arm+sign*spread*elbow,shoulder+reach*elbow,.08*reach]
        joints[side+'Hand'] = [arm+sign*spread,shoulder+reach,.08*reach]
    return joints


def compact_skeleton(shoulder, base, reach, width, radius):
    """Lay out the continuous head and torso and the two short limb chains in canvas units."""
    center = 500.
    hip = base - min(95., (1000-base)*.44)
    joints = dict(hips=[center, hip], chest=[center, shoulder+.26*(hip-shoulder)],
                  upperChest=[center, shoulder], neck=[center, shoulder*.75], head=[center, shoulder*.37])
    # The arm and leg roots are buried inside the torso. These are the
    # same attachment stations used by the registered cutouts.
    arm = reach/.875
    leg = (1000-hip)/.89
    for side, sign in (('right', -1), ('left', 1)):
        x = center + sign*.91*radius
        for bone, at in zip(('UpperArm','LowerArm','Hand'), (.125,.4375,.75)):
            joints[side+bone] = [x, shoulder+arm*(at-.125), radius*.44]
        x = center + sign*.166*width
        joints[side+'UpperLeg'] = [x, hip]
        joints[side+'LowerLeg'] = [x, 1000-leg*.545]
        joints[side+'Foot'] = [x, 1000-leg*.205]
        joints[side+'Toes'] = [x, 1000-leg*.059, leg*.17]
    return joints


def seat_collar(positions, rest, height):
    """Ease a registered neckline below the jaw without moving the sockets or head."""
    # Sleeve-only panels can be fitted to just the two arms.
    if 'neck' not in rest:
        return
    neck = rest['neck']
    left, right = rest['leftUpperArm'], rest['rightUpperArm']
    jaw = neck[1] + NECK_INSET*height
    gap = .5*(left[1]+right[1]) - jaw
    half = .5*abs(left[0]-right[0])
    x = abs(positions[:, 0]-neck[0])
    y = positions[:, 1]
    # Match the radius of the neck sweep. Leave a low or open neckline alone.
    radius = .32*half
    top = y[x <= radius].min(initial=jaw+gap)
    drop = min(.48*gap, jaw+.16*gap-top)
    if drop <= 0.:
        return
    side = np.clip((half-x)/(half-radius), 0., 1.)
    down = np.clip((rest['chest'][1]-y)/(rest['chest'][1]-top), 0., 1.)
    y += drop * side**2*(3.-2.*side) * down**2*(3.-2.*down)


def neck_volume(rest, skin):
    """Bridge the skull base and collar with a closed, skinned neck."""
    from .image_sweep import build_sweep

    base, pivot, head = (rest[key] for key in ('upperChest','neck','head'))
    radius = .16*(rest['leftUpperArm'][0]-rest['rightUpperArm'][0])
    path = [[*p, r*radius, .94*r*radius] for p, r in (
        (.75*head+.25*pivot, 1.15), (pivot, 1.), (.65*base+.35*pivot, 1.22))]
    colour = np.clip(np.array(skin)*[.95,.87,.86], 0., 255.)
    tile = np.full((2,2,4), [*colour,255], dtype=np.uint8)
    return build_sweep(path, tile)
