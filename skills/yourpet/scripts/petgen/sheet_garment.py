"""Sweep the garment from measured sections. Unwrap paint along the same meridians."""

import cv2
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter1d, label

from .image_volume import _normals, build_layer_volume
from .sheet_rig import seat_collar
from .sheet_sections import _span, _align
from .sheet_drape import cloth_edge, drape_sections, ease as _ease, lining_colour


class Panel:
    """The waist and flare belong to the dress. Keep asymmetric attachments outside it."""

    def __init__(self, tile, center=None):
        self.tile = tile
        h, w = tile.shape[:2]
        self.rows = np.arange(h)
        l, r = _span(tile, self.rows)
        self.center = float(np.median((l + r)[h // 6 : h // 3]) / 2) if center is None else center
        self.radius = np.maximum(1.0, np.minimum(self.center - l, r - self.center))
        # The side of a swept skirt ends at the widest point. Below that
        # point the drawing is a curved hem seen from slightly above.
        lower = int(0.70 * h)
        peak = lower + np.argmax(self.radius[lower:])
        self.peak = max(peak, int(0.79 * h))
        self.radius[self.peak :] = self.radius[self.peak]
        solid = tile[:, :, 3] >= 128
        edge = h - 1 - solid[::-1].argmax(axis=0)
        self.bottom = gaussian_filter1d(edge.astype(float), max(0.6, w * 0.007))
        near = distance_transform_edt(~solid, return_distances=False, return_indices=True)
        self.paint = tile[tuple(near)][:, :, :3]

    def project(self, t, across):
        h, w = self.tile.shape[:2]
        x = self.center + self.radius[-1] * across
        edge = np.interp(x, np.arange(w), self.bottom)
        # Straighten the curved illustration into a common seam in UV
        # space. All three views reach their own hem at the same latitude.
        hem = _ease((t - 0.61) / 0.39)
        y = t * (h - 1) - hem * np.minimum(h - 1 - edge, h - self.peak)
        radius = np.interp(y, self.rows, self.radius)
        # Do not spread a thin dark outline across the side of a dress.
        # Both views keep a one-to-one projection near the buttons.
        inside = across * (1.0 - 0.061 * _ease((abs(across) - 0.70) / 0.3))
        return self.center + radius * inside, y

    def sample(self, t, across):
        x, y = self.project(t, across)
        return cv2.remap(
            self.paint, x.astype('f'), y.astype('f'), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        ).astype('f')


def _texture(front, back, profile, phase, phi):
    sin, cos = np.sin(phi), np.cos(phi)
    t = phase[:, None]
    # At the lateral seams both charts receive the same texels.
    primary = front.sample(t, sin)
    posterior = back.sample(t, -sin)
    mix = _ease((cos + 0.18) / 0.36)[None, :, None]
    rgb = posterior + (primary - posterior) * mix
    if profile is not None:
        row = _align(front.tile, profile.tile, 'outfit', t)
        side = profile.sample(row, -cos)
        weight = _ease((0.54 - abs(cos)) / 0.32)[None, :, None]
        rgb += (side - rgb) * weight
    return cv2.cvtColor(np.clip(rgb + 0.5, 0, 255).astype('uint8'), cv2.COLOR_RGB2RGBA)


def _attachment(region, panel, part, height):
    """Retain a projecting tail as a separate volume with its original paint."""
    tile = panel.tile
    h, w = tile.shape[:2]
    margin = abs(np.arange(w) - panel.center) - panel.radius[:, None]
    significant = (tile[:, :, 3] >= 128) & (margin > 0.052 * w)
    # Grow back to the anchor *through paint*. An empty gap between a
    # bow and an attachment must not pick up a stripe of the skirt.
    if not significant.any():
        return
    mask = binary_dilation(
        significant, mask=(tile[:, :, 3] >= 128) & (margin > -0.03 * w), iterations=max(1, round(0.115 * w))
    )
    islands, _ = label(mask, structure=np.ones((3, 3)))
    area = np.bincount(islands[margin > 0.068 * w].ravel(), minlength=islands.max() + 1)
    area[0] = 0
    keep = area[islands] > 0.003 * w * h
    if not keep.any():
        return
    paint = tile.copy()
    paint[~keep] = 0
    extra = build_layer_volume(paint, 0.0, 0.036, sample_step=max(1.0, h / 200), back_rgba=paint)
    x, y, width, length = part['placement']
    pos = extra['positions']
    # Seat the root inside the fitted hem and curve the projecting tip
    # towards the back. The root must follow the same taper as the cloth.
    root = np.flatnonzero(keep.any(axis=1))[-1]
    arc = _ease((root - pos[:, 1]) / max(1.0, np.ptp(np.where(keep)[0])))
    pos[:, 0] = x + (pos[:, 0] + 0.5) * width / w
    pos[:, 1] = y + (pos[:, 1] + 0.5) * length / h
    pos[:, 2] = height * (pos[:, 2] / h - 0.087 * arc)
    inside = distance_transform_edt(np.pad(keep, 1))[1:-1, 1:-1]
    _, near = distance_transform_edt(inside < min(inside.max(), max(1.0, w * 0.017)), return_indices=True)
    region['side_rgba'] = tile[tuple(near)]
    n = len(region['positions'])
    region['side_uv'] = np.vstack((np.zeros((n, 2)), extra['uv']))
    region['classified_views'] = True
    for key in ('front_uv', 'back_uv', 'uv'):
        region[key] = np.vstack((region[key], extra['uv']))
    region['positions'] = np.vstack((region['positions'], pos))
    region['triangles'] = np.vstack((region['triangles'], extra['triangles'] + n))
    region['face_material'] = np.r_[region['face_material'], np.full(len(extra['triangles']), 2)]


def garment(tile, rear, profile, part, height, rest):
    x, y, width, length = part['placement']
    h, w = tile.shape[:2]
    center = height * 0.5
    front = Panel(tile, (center - x) * w / width - 0.5)
    back = Panel(rear)
    side = Panel(profile) if profile is not None else None
    steps, rings = 160, int(np.clip(length * 0.26, 90, 172))
    t = np.linspace(0.0, 1.0, rings)
    theta = np.arange(steps) * 2 * np.pi / steps
    sin, cos = np.sin(theta), np.cos(theta)
    _, v = front.project(t[:, None], sin)
    # Preserve high waist and shoulder positions. Only redistribute the
    # last portion of the meridian to reach the widest hem ring.
    phase = t - _ease((t - 0.61) / 0.39) * (1.0 - front.peak / (h - 1))
    radius = gaussian_filter1d(np.interp(phase * (h - 1), front.rows, front.radius), 1.45) * width / w
    row, offset, scale = np.array(part['depthProfile']).T
    depth = part['thickness'] * height * 0.5 * np.interp(t, row, scale)
    depth = np.clip(0.76 * radius, depth * 0.55, depth * 1.22)
    side_depth = None
    if side is not None:
        s = _align(tile, profile, 'outfit', t)
        sizes = np.interp(s * (len(profile) - 1), side.rows, side.radius)
        side_depth = sizes * length / len(profile)
        upper = (t > 0.16) & (t < 0.36)
        depth = np.clip(sizes * np.median(depth[upper] / sizes[upper]), depth * 0.76, depth * 1.14)
    depth = gaussian_filter1d(np.minimum(depth, 1.28 * radius), 3.0)
    paint = _texture(front, back, side, t, theta)
    radius, depth, folds, free, panel = drape_sections(t, radius, depth, paint, side_depth)
    # Turn the final lip in slightly, matching a hanging edge rather
    # than continuing the last flare past the painted hem.
    turn = _ease((t - 0.95) / 0.05)
    px = center + (radius[:, None] * (1.0 - 0.032 * turn[:, None]) + folds) * sin
    # Follow the painted lower contour and the foreshortened side arcs.
    _, rear_edge = back.project(t[:, None], -sin)
    edges = rear_edge / (len(rear) - 1)
    edges += _ease((cos + .2) / .4) * (v / (h - 1) - edges)
    rise = gaussian_filter1d(np.maximum(t[:, None] - edges, 0.), 2.7, axis=1, mode='wrap')
    py = y + length * (t[:, None] - .145 * rise)
    py -= (.061 * free**2 * depth)[:, None] * sin**2
    pz = (depth[:, None] * (1.0 - 0.032 * turn[:, None]) + folds) * cos + height * np.interp(t, row, offset)[
        :, None
    ]
    if rest is not None and part.get('sleeveClearance'):
        for arm, sign in [('left', 1), ('right', -1)]:
            shoulder = rest[arm + 'UpperArm']
            reach = np.linalg.norm(rest[arm + 'Hand'] - shoulder)
            along = (py - shoulder[1]) / reach
            edge = abs(shoulder[0] - center) + reach * (0.275 * along - 0.04)
            contact = _ease((radius[:, None] - edge) / (0.035 * reach))
            roll = _ease((sign * (px - center) - edge + reach * 0.13) / (0.17 * reach))
            pz -= reach * 0.11 * contact * roll * _ease((along - 0.25) / 0.25) * _ease((1.19 - along) / 0.25)
    xyz = np.stack((px, py, pz), axis=-1)
    shell_faces = (rings - 1) * steps * 2
    lining = lining_colour(t, paint)
    xyz, t = cloth_edge(xyz, t, free, folds)
    rings = len(t)
    u, v = front.project(t[:, None], sin)
    grid = np.arange(rings * steps).reshape(rings, steps)
    a, b, c, d = grid[:-1], np.roll(grid[:-1], -1, axis=1), np.roll(grid[1:], -1, axis=1), grid[1:]
    faces = np.stack((a, b, d, b, c, d), axis=2).reshape(-1, 3)
    # Leave the hem open. The two-sided cloth shows its underside on a tilt.
    pos = xyz.reshape(-1, 3)
    angle = np.tile(theta, rings)
    tt = np.repeat(t, steps)
    charts = (np.cos(angle[faces]).mean(axis=1) < 0).astype('uint8')
    region = dict(
        positions=pos,
        triangles=faces,
        face_material=charts,
        hem_return=slice(shell_faces + 2*steps, len(faces)),
        lining_rgba=lining,
        facing=np.flatnonzero(panel.ravel()[faces[:shell_faces]].mean(axis=1)>.5),
        uv=(np.column_stack((u.ravel(), v.ravel())) + 0.5) / (w, h),
        fit_to_front=False,
    )
    rows = max(h, len(rear), len(profile) if profile is not None else 0)
    columns = max(384, 2 * w)
    for name, mid in [('front', 0.0), ('back', np.pi)]:
        phi = mid + np.linspace(-np.pi / 2, np.pi / 2, columns)
        region[name + '_rgba'] = _texture(front, back, side, np.linspace(0.0, 1.0, rows), phi)
        longitude = np.arctan2(np.sin(angle - mid), np.cos(angle - mid)) / np.pi + 0.5
        region[name + '_uv'] = (
            np.column_stack((np.clip(longitude, 0, 1) * (columns - 1), tt * (rows - 1))) + 0.5
        ) / (columns, rows)
    if not part.get('separateExtension'):
        _attachment(region, front, part, height)
    if rest is not None and part.get('sleeveClearance'):
        seat_collar(region['positions'], rest, height)
    region['normals'] = _normals(region['positions'], region['triangles'])
    region['double_sided'] = True
    return region
