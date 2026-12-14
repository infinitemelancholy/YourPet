"""Construct a connected palm, wrist, thumb and four fingers from rest landmarks."""
import numpy as np
from skimage.measure import marching_cubes

from .image_volume import _normals


FINGERS = (
    ('Little', -.33, .79, -.055), ('Ring', -.12, .91, -.015),
    ('Middle', .10, .94, .01), ('Index', .31, .85, .04),
)
THUMB = ('Thumb', .30, .58, .43)


def _basis(form, rest):
    wrist = rest[form['wrist']]
    tip = np.asarray(form['tip'], dtype=float)
    direction = tip - wrist
    length = np.linalg.norm(direction)
    width = float(form['palmWidth'])
    if not np.isfinite(length + width) or min(length, width) <= 0:
        raise ValueError('A hand needs separate wrist and fingertip points and a positive palm width')
    direction /= length
    transverse = np.cross(direction, [0., 0., 1.])
    if np.linalg.norm(transverse) < 1e-6:
        transverse = np.cross(direction, [0., 1., 0.])
    transverse /= np.linalg.norm(transverse)
    transverse *= np.sign(form['thumbSide'])
    normal_axis = np.cross(transverse, direction)
    if normal_axis[2] < 0:
        normal_axis = -normal_axis
    return wrist, direction*length, transverse*width, normal_axis, width


def finger_joints(form, rest):
    wrist, along, across, _, _ = _basis(form, rest)
    side = form['wrist'][:-4]
    for digit, lateral, finish, spread in (*FINGERS, THUMB):
        thumb = digit == 'Thumb'
        start = .22 if thumb else .45
        segments = ('Metacarpal','Proximal','Distal') if thumb else ('Proximal','Intermediate','Distal')
        parent = form['wrist']
        for name, t in zip(segments, (.09, .48, .83)):
            key = side+digit+name
            yield key, parent, wrist+along*(start+(finish-start)*t)+across*(lateral+spread*t)
            parent = key


def bind_fingers(local, form, keys, ids, weights):
    """Blend along each digit, keeping the palm rigid at the rotating cuff."""
    x, y = local[:, :2].T
    thumb = (x > .44) & (y < .72)
    order = np.argmin(abs(x[:, None]-np.array([k[1] for k in FINGERS])), axis=1)
    order[thumb] = 4
    ids[:] = 0
    weights[:] = 0.
    ids[:, 0] = keys.index(form['wrist'])
    weights[:, 0] = 1.
    for j, (digit, lateral, finish, spread) in enumerate((*FINGERS, THUMB)):
        start = .22 if j == 4 else .45
        t = ((y-start)*(finish-start)+(x-lateral)*spread) / ((finish-start)**2+spread**2)
        segments = ('Metacarpal','Proximal','Distal') if j == 4 else ('Proximal','Intermediate','Distal')
        parent = form['wrist']
        for name, center in zip(segments, (.09, .48, .83)):
            key = form['wrist'][:-4]+digit+name
            blend = np.clip((t-center)/.32+.5, 0., 1.)
            if j == 4:
                blend *= np.clip((x-.40)/.12, 0., 1.)
            hit = (order == j) & (blend > 0)
            f = blend[hit]**2*(3.-2.*blend[hit])
            ids[hit, :2] = keys.index(parent), keys.index(key)
            weights[hit, 0], weights[hit, 1] = 1.-f, f
            parent = key


def build_hand(form, rest, footprint):
    wrist, along, across, normal_axis, width = _basis(form, rest)
    articulated = form.get('articulated', False)

    step = .021 if articulated else .026
    lower = np.array([-.77, -.38, -.34])
    axes = [np.arange(a, b, step) for a, b in zip(lower, [.95, 1.14, .35])]
    x, y, z = np.meshgrid(*axes, indexing='ij')
    def oval(cx, cy, cz, rx, ry, rz):
        return (np.sqrt(((x-cx)/rx)**2 + ((y-cy)/ry)**2 + ((z-cz)/rz)**2) - 1.) * min(rx, ry, rz)
    def join(a, b, blend):
        h = np.maximum(blend - np.abs(a-b), 0.) / blend
        return np.minimum(a, b) - h*h*blend*.25
    def finger(x0, y0, x1, y1, rx, rz):
        dx, dy = x1-x0, y1-y0
        t = np.clip(((x-x0)*dx + (y-y0)*dy)/(dx*dx+dy*dy), 0., 1.)
        if articulated:
            # Round both knuckles and taper the distal phalanx into the pad.
            knuckle = np.exp(-((t-.48)/.095)**2)+np.exp(-((t-.83)/.075)**2)
            rx = rx*(1.+.055*knuckle-.105*t)
            rz = rz*(1.+.078*knuckle-.074*t)
        return (np.sqrt(((x-x0-t*dx)/rx)**2 + ((y-y0-t*dy)/(.72*rx))**2
                        + ((z-.025*t)/rz)**2) - 1.) * np.minimum(rx, rz)
    cuff = oval(0., 0., 0., .325, .25, .24) if articulated else oval(-.02, .018, 0., .26, .32, .125)
    field = join(oval(0., .33, 0., .47, .34, .155), cuff, .06)
    for _, lateral, finish, spread in FINGERS:
        # Leave a voxel of air between adjacent shafts above the webbing.
        field = join(field, finger(lateral, .45, lateral+spread, finish, .086 if articulated else .116, .082),
                     .016 if articulated else .042)
    thumb_tip = THUMB[1]+THUMB[3] if articulated else .63
    field = join(field, finger(.30, .22, thumb_tip, .58, .115 if articulated else .13, .094), .07)
    vertices, faces, _, _ = marching_cubes(field.astype('f4'), level=0., spacing=(step, step, step))
    local = vertices + lower
    xyz = (wrist + local[:, :1]*across + local[:, 1:2]*along
           + local[:, 2:3]*width*normal_axis)
    normals = _normals(xyz, faces)
    if np.sum((xyz-xyz.mean(axis=0))*normals) < 0.:
        faces = faces[:, ::-1]
        normals = -normals
    mapping = np.column_stack(((local[:, 0]+.77)/1.72, (local[:, 1]+.38)/1.52)).clip(0., 1.)
    color = np.asarray(form['skin'], dtype=float)
    gy, gx = np.mgrid[0:96,0:96] / 95.
    warmth = .36*(2.*gx-.9)**2 + .30*gy + .18*np.cos(gy*5.)**2
    paint = np.empty((96, 96, 4), dtype=np.uint8)
    paint[:, :, :3] = np.clip(color[None,None,:]-warmth[:,:,None]*[4.,18.,19.], 0., 255.)
    paint[:, :, 3] = 255
    side = ((normals[faces].mean(axis=1) @ normal_axis) < 0.).astype(np.uint8)
    weight = np.clip((local[:, 1]+.24)/.37, 0., 1.)
    region = dict(positions=xyz, normals=normals, triangles=faces, uv=mapping, face_material=side,
                front_rgba=paint, back_rgba=paint, support=footprint, fit_to_front=False,
                joint_blend=weight*weight*(3.-2.*weight))
    if articulated:
        region['digits'] = local
        u, v = gx*1.72-.77, gy*1.52-.38
        finger_edge = np.zeros_like(v)
        for _, lateral, finish, spread in FINGERS:
            ray = lateral+spread*np.clip((v-.45)/(finish-.45), 0., 1.)
            finger_edge = np.maximum(finger_edge, np.exp(-((u-ray)/.085)**4))
        edge = (1.-finger_edge)*np.clip((v-.5)/.13, 0., 1.)
        paint[:, :, :3] = np.clip(paint[:, :, :3]-edge[:, :, None]*[35, 59, 52], 0, 255)
        palm = paint.copy()
        crease = np.exp(-((v-.42-.21*u*u)/.019)**2)*np.exp(-(u/.37)**6)
        thenar = np.exp(-((u-.13-1.65*(v-.22)**2)/.026)**2)*np.exp(-((v-.26)/.18)**4)
        shade = (crease+.84*thenar)[:, :, None]
        palm[:, :, :3] = np.clip(paint[:, :, :3]-shade*[36, 52, 46]-[1, 5, 6], 0, 255)
        region['back_rgba'] = palm
        for _, lateral, finish, spread in FINGERS:
            nail = np.exp(-(((u-lateral-spread)/.065)**2+((v-finish+.026)/.059)**2)**2)
            paint[:, :, :3] = np.clip(paint[:, :, :3]+nail[:, :, None]*[14, 9, 14], 0, 255)
    return region
