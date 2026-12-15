"""Reconstruct a projecting accessory from registered rear and profile silhouettes."""
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.measure import marching_cubes

from .image_volume import _normals
from .sheet_model import outer_texture


def rear_volume(rear, profile, outlines, height, garment):
    """Intersect the two silhouette volumes, keeping both original paint charts."""
    required = {'back', 'side', 'backAxis', 'backTop', 'backHeight', 'sideHeight', 'facing'}
    if not isinstance(outlines, dict) or not required.issubset(outlines):
        raise ValueError('Supply rear and side polygons, backAxis, backTop, backHeight, sideHeight and facing')
    if outlines['facing'] not in ('left', 'right') or min(outlines['backHeight'], outlines['sideHeight']) <= 0:
        raise ValueError('Use positive standing heights and a left or right facing profile')
    back, x0, y0 = outer_texture(rear, outlines['back'], with_origin=True)
    side = outer_texture(profile, outlines['side'])
    if outlines['facing'] == 'right':
        side = side[:, ::-1]
    scale = height / outlines['backHeight']
    # The profile faces left here. Its x axis increases away from the spine.
    # Sample both views on a shared vertical grid while preserving aspect
    # and scale independently across the two photographs.
    width = scale * back.shape[1]
    length = scale * len(back)
    depth = height * side.shape[1] / outlines['sideHeight']
    shape = np.maximum(8, np.ceil(np.array([width, length, depth]) * 72 / max(width, length, depth))).astype(int)
    nx, ny, nz = shape

    def chart(tile, columns):
        valid = tile[:, :, 3] >= 128
        samples = cv2.resize(valid.astype('f'), (int(columns), int(ny)), interpolation=cv2.INTER_AREA)
        mask = np.pad(samples >= .5, 2)
        sdf = distance_transform_edt(mask) - distance_transform_edt(~mask)
        # Keep bilinear filtering at a silhouette edge inside painted pixels.
        fill = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        return sdf, tile[tuple(fill)]

    a, back_paint = chart(back, nx)
    b, side_paint = chart(side, nz)
    field = np.minimum(a.T[:, :, None], b[None, :, :])
    field = gaussian_filter(field, .85)
    if field.max() <= 0:
        raise ValueError('Rear and side outlines must share a visible span')
    grid, faces, _, _ = marching_cubes(field, 0., gradient_direction='ascent', allow_degenerate=False)
    u, v, d = ((grid-1.5) / shape).T
    x = height*.5 + scale*(outlines['backAxis']-x0) - width*u
    y = scale*(y0-outlines['backTop']) + length*v
    # Place the nearest profile edge just inside the local garment, not
    # at the widest point of a flared skirt or on the surface of the hair.
    base = d < d.min()+.055
    anchor = np.array([x[base].mean(), y[base].mean()])
    behind = garment[garment[:, 2] < 0]
    nearest = np.linalg.norm(behind[:, :2]-anchor, axis=1).argmin()
    seat = behind[nearest]
    if np.linalg.norm(seat[:2]-anchor) > .06*height:
        raise ValueError('The profile attachment root must meet the back of the outfit')
    z = seat[2] - depth*(d-d.min()-.08)
    xyz = np.column_stack((x, y, z))
    normals = _normals(xyz, faces)
    direction = np.abs(normals[faces].mean(axis=1))
    lateral = direction[:, 0] > direction[:, 2]
    uv = np.column_stack((u, v))
    return dict(positions=xyz, normals=normals, triangles=faces, uv=uv,
                front_rgba=back_paint, back_rgba=side_paint, back_uv=np.column_stack((d, v)),
                face_material=lateral.astype('uint8'))
