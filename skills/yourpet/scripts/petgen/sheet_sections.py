"""Fit skinned cross-sections and register lateral paint in the rest pose."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, distance_transform_edt


def _span(tile, row):
    mask = tile[:, :, 3] >= 128
    rows = np.flatnonzero(mask.any(axis=1))
    left = mask[rows].argmax(axis=1) - 0.5
    right = mask.shape[1] - 0.5 - mask[rows, ::-1].argmax(axis=1)
    edges = gaussian_filter1d(np.stack((left, right)), max(0.7, len(tile) * 0.004), axis=1)
    return np.array([np.interp(row, rows, x) for x in edges])


def _align(front, profile, name, t):
    """Match the strongest horizontal seam between related cells, independent of scale."""
    from .sheet_details import _seam

    if name == 'head':
        # A crest or a single wisp can stand well above the cranium.
        def crown(paint):
            width = (paint[:, :, 3] >= 128).sum(axis=1)
            return np.argmax(width > width.max() * 0.32) / len(width)

        a, b = crown(front), crown(profile)
    else:
        window = (0.27, 0.58) if name == 'outfit' else (0.69, 0.91)
        a, b = [_seam(p, *window) / len(p) for p in (front, profile)]
    # A contrasting band on one side may be a different ornament.
    delta = np.clip(b - a, -0.08, 0.08)
    return np.interp(t, [0.0, a, 1.0], [0.0, a + delta, 1.0])


def fit_section(region, part, height, profile):
    """Use horizontal sections through the solid, including its last painted rows.

    A Euclidean distance field treats the cuff and sole as rounded ends. Fit
    their front-to-back extent independently from the vertical distance to
    the edge. The paired faces still share the original silhouette vertices.
    """
    front = region['front_rgba']
    h, w = front.shape[:2]
    name = part['id']
    width, length = part['placement'][2:]
    u, t = region['uv'].T
    row = t * h - 0.5
    left, right = _span(front, row)
    axis = (right + left) * 0.5
    radius = (right - left) * 0.5
    across = (u * w - 0.5 - axis) / radius
    z = region['positions'][:, 2]
    base = np.full(len(z), part['centerDepth'] * height)
    depth = np.full(len(z), 0.5 * part['thickness'] * height)
    if 'depthProfile' in part:
        y, offset, scale = np.array(part['depthProfile']).T
        base += height * np.interp(t, y, offset)
        depth *= np.interp(t, y, scale)
    original = z - base
    front_radius = radius * width / w
    leg = name.endswith('Leg')
    if name == 'head':
        # Keep the original narrow ornaments independently of skull depth.
        strength = 0.44 * np.clip((front_radius / depth - 0.52) / 0.4, 0.0, 1.0)
    else:
        # A slim ankle needs less volume than a calf or a puffed cuff.
        depth = np.clip(
            front_radius * (1.0 + 0.68 * np.clip((t - 0.81) / 0.1, 0, 1) * leg), 0.6 * depth, 1.18 * depth
        )
        strength = 0.86

    if profile is not None:
        v = _align(front, profile, name, t)
        start, end = _span(profile, v * len(profile) - 0.5)
        px = length / len(profile)
        measured = (end - start) * 0.5 * px
        # Horizontal scale may differ between cells. Calibrate on the
        # main mass, excluding the collar and the end of the extremity.
        sample = (t > 0.18) & (t < 0.64) & (abs(across) < 0.7)
        factor = np.median(depth[sample] / measured[sample])
        fitted = measured * factor
        depth = np.clip(fitted, 0.68 * depth, 1.20 * depth)
        if leg:
            # The ankle, not the midpoint of the foot, carries the weight.
            # Locate the toe from the forward edge of the side drawing.
            shift = (np.median((start + end)[sample]) - start - end) * 0.5 * px * factor
            base += np.clip(shift, 0.0, 0.65 * depth) * np.clip((t - 0.78) / 0.1, 0, 1) * 0.52

    radial = np.sqrt(np.maximum(0.0, 1.0 - across**2))
    # Stay on the shared rim and preserve narrow ribbons and holes.
    rim = np.clip(np.abs(original) / (0.14 * depth), 0.0, 1.0)
    influence = strength * rim * np.clip((1.02 - abs(across)) / 0.09, 0.0, 1.0)
    z += influence * (base + np.sign(original) * depth * radial - z)
    # A matching ornament can appear on both drawings. Use the side of
    # the head for shape only, keeping a single painted fringe and crown.
    if profile is None or name == 'head':
        return None
    # Project each side by its local depth. The two sides have the same
    # anatomical front direction. Do not flip the toe toward the heel.
    cosine = np.clip((z - base) / depth, -1.0, 1.0)
    uv = np.column_stack(((start + (end - start) * (0.5 - 0.48 * cosine) + 0.5) / profile.shape[1], v))
    tri = region['triangles']
    flank = abs(across[tri].mean(axis=1))
    lateral = (flank > 0.86) & (flank < 1.04)
    if leg:
        rear = (t[tri].mean(axis=1) > 0.78) & (cosine[tri].mean(axis=1) < 0.0)
        lateral |= rear
    # A concave contour can leave narrow transparent holes between a
    # frill and the sleeve. Project through the closest painted texel.
    void = profile[:, :, 3] < 128
    near = distance_transform_edt(void, return_distances=False, return_indices=True)
    paint = profile[tuple(near)].copy()
    paint[:, :, 3] = 255
    return dict(side_uv=uv, side_rgba=paint, classified_views=True, lateral=lateral)


def drape_hair(hair, cloth, rest, height, sections=None, attachment=None):
    """Keep the long locks outside the back of the bodice and flaring skirt."""
    from scipy.ndimage import maximum_filter1d
    from .image_volume import _normals

    x, y, z = hair['positions'].T
    cx, cy, cz = cloth['positions'].T
    # Measure the embroidered back rather than a projecting tail.
    mid = rest['hips'][0]
    core = abs(cx - mid) < height * 0.07
    rows = np.linspace(cy.min(), cy.max(), 160)
    bins = np.minimum(np.searchsorted(rows, cy[core]), len(rows) - 1)
    depth = np.zeros(len(rows))
    np.maximum.at(depth, bins, -cz[core])
    envelope = gaussian_filter1d(maximum_filter1d(depth, 15), 5)
    nape = rest['neck'][1]
    drape = np.clip((y - nape + 0.08 * height) / (0.23 * height), 0, 1)
    drape *= drape * (3.0 - 2.0 * drape)
    # Keep the length of the locks attached to the torso on head turns.
    hair['joint_blend'] = drape * 0.94
    side = np.clip(abs(x - mid) / (0.25 * height), 0.0, 1.0)
    target = np.interp(y, rows, envelope) + height * (0.071 - 0.077 * side**2)
    z -= drape * np.maximum(0.0, target - 0.12 * height)
    if sections:
        # The profile spans both garment and hair. Subtract the dressed front
        # before fitting the back arc. A projecting accessory can also
        # contribute to the outline, especially at the tips of long hair.
        grid = np.linspace(0, height, len(sections['depth']))
        front = np.zeros_like(rows)
        np.maximum.at(front, bins, cz[core])
        front = gaussian_filter1d(maximum_filter1d(front, 9), 4)
        rear = np.array(sections['depth'])*height - np.interp(grid, rows, front)
        rear = np.maximum(rear, np.interp(grid, rows, envelope))
        radius = np.interp(y, grid, gaussian_filter1d(sections['width'], 6))*height*.5
        across = np.clip(abs(x-mid)/radius, 0, 1)
        back = np.zeros_like(grid)
        np.maximum.at(back, np.rint(y/height*(len(grid)-1)).astype(int), -z)
        gap = gaussian_filter1d(rear - maximum_filter1d(back, 3), 4)
        fullness = np.clip(np.interp(y, grid, gap), 0, .13*height)
        # Sweep the outer locks around the flanks, keeping the centre behind
        # the skirt. A loose strand may extend beyond the reference outline.
        sweep = np.minimum(.33*radius, .12*height)*across**2
        root = sections['crownDepth']*height*np.minimum(1., y/(.12*height))
        # Expand the outer layers more than the underside touching the
        # garment. Let thin tips settle back towards the dressed surface.
        clearance = -z - np.interp(y, rows, envelope)
        outer = np.clip((clearance/height - .018)/.075, 0., 1.)
        outer *= outer*(3.-2.*outer)
        z += drape*(sweep*.83 - fullness*outer*(1-across**2)) - (1-drape)*root*(1-across**2)
    if attachment is not None and y.max() >= attachment['positions'][:, 1].min():
        # The profile includes the projecting accessory. Keep the central
        # locks in the space between its raised end and the dressed back.
        ax, ay, az = attachment['positions'].T
        seat = -az <= np.interp(ay, rows, envelope) + .04*height
        if seat.any():
            gap = .018*height
            shoulder = ay[seat].min() - gap
            distance = np.maximum(ax.min()-x, x-ax.max())
            middle = np.clip(1. - (distance-gap)/(.09*height), 0., 1.)
            middle *= middle*(3.-2.*middle)
            # Taper only the locks crossing the root. Remapping their length
            # avoids collapsing the tips into one row of triangles.
            start = min(nape, shoulder-.12*height)
            amount = max(0., y.max()-shoulder) / (y.max()-start)
            y -= middle * np.maximum(0., y-start) * amount
            weight = np.clip((y-ay.min()+.16*height)/(.14*height), 0., 1.)
            weight *= weight*(3.-2.*weight)
            hair['pelvis_blend'] = weight*middle
            raised = ay < shoulder
            if raised.any():
                front = np.interp(y, rows, envelope) + .004*height
                room = np.maximum(0., (-az[raised]).min()-gap-front)
                span = np.maximum(0., -z-front)
                ratio = np.minimum(1., room/max(span[weight > 0].max(), 1.))
                z += weight * middle * span * (1.-ratio)
    hair['normals'] = _normals(hair['positions'], hair['triangles'])
