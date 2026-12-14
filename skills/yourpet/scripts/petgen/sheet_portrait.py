"""Bind a character's facial paint in rest space, independently of its headwear."""

import cv2
import numpy as np
from PIL import Image


def _frame(head):
    x, y, w, h = head['placement']
    left, top, right, bottom = head['crop']
    return np.array([x, y]), np.array([w/(right-left), h/(bottom-top)])


def bind(head, portrait):
    """Register both eyes and the mouth in the new cutout's pixel coordinates."""
    origin, step = _frame(head)
    start, pitch = _frame(portrait)
    face = np.array(portrait['face'], dtype=float)
    points = face[:6].reshape(-1, 2)
    points[:] = (start + (points+.5)*pitch - origin)/step - .5
    face[6:] *= (pitch/step)[[0, 1, 0]]
    head['portrait'] = portrait
    return face.round(5).tolist()


def _overlay(tile, head, face):
    portrait = head['portrait']
    with Image.open(portrait['png']) as atlas:
        source = np.asarray(atlas.crop(portrait['crop']).convert('RGBA'))
    # Sample the original at the same physical position. Keep the new
    # silhouette, ears, side locks, bangs and everything behind the face.
    origin, step = _frame(head)
    start, pitch = _frame(portrait)
    y, x = np.indices(tile.shape[:2], dtype='f')
    uv = ((origin-start + (np.stack((x,y),axis=-1)+.5)*step)/pitch-.5).astype('f')
    sample = cv2.remap(source, uv, None, cv2.INTER_CUBIC)
    lx, ly, rx, ry, mx, my, w, h, lip = face
    # Include the old lower lashes when a taller hat shifted the drawn
    # eyes down. Feather out towards the cheek, away from the crease.
    lo = np.where(y>ly, 1.39, 1.07)
    distance = np.minimum(((x-lx)/w)**2+((y-ly)/(lo*h))**2, ((x-rx)/w)**2+((y-ry)/(lo*h))**2)
    distance = np.minimum(distance, ((x-mx)/(lip+.63*w))**2+((y-my)/h)**2)
    distance = np.minimum(distance, ((x-mx)/(1.28*w))**2+((y-.5*(ly+my))/(my-ly))**2)
    weight = np.clip((1.60-np.sqrt(distance))/.27, 0., 1.) * (sample[:,:,3]/255.)
    tile[:,:,:3] = np.rint(tile[:,:,:3]+(sample[:,:,:3].astype(float)-tile[:,:,:3])*weight[:,:,None])
    if portrait.get('scale'):
        return portrait['scale']
    # Older projects saved landmarks but no opening estimate. Measure
    # their original chart once in its own pixel scale.
    from .face_topology import eyelids
    lids = eyelids(source, portrait['face'])
    return _scale(lids[:,:source.shape[1],3], portrait['face'], False)


def _scale(mask, face, compact):
    # Measure *painted* coverage relative to the distance between the eyes.
    # A tiny dot, a foreshortened real eye, or a hidden eye must never be
    # enlarged to fill an illustrated socket. A compact body has no chin
    # or human jaw constraint, so use only the spacing of its own pair.
    lx, ly, rx, ry = face[:4]
    span = np.hypot(rx-lx, ry-ly)
    y, x = np.nonzero(mask > 120)
    areas, heights = [], []
    for cx, cy in [(lx,ly), (rx,ry)]:
        local = (abs(x-cx)<.48*span) & (abs(y-cy)<.38*span)
        if not local.any():
            return 1., 1.
        areas.append(local.sum()/span**2)
        heights.append(np.ptp(np.percentile(y[local], [2,98]))/span)
    # Limit unusually broad openings, preserving paired asymmetry. Use
    # the smaller side so that one strand of hair cannot resize both eyes.
    across = min(1., np.sqrt(.295/min(areas)))
    down = across if compact else min(across, .49/max(.49, min(heights)))
    return max(.8, across), max(.8, down)


def fit(atlas, head, face):
    """Return one registered chart for the mesh, UVs, eyelids and expressions."""
    from .face_topology import eyelids

    left, top, right, bottom = head['crop']
    tile = atlas[top:bottom, left:right].copy()
    if 'portrait' in head:
        sx, sy = _overlay(tile, head, face)
    else:
        lids = eyelids(tile, face)
        sx, sy = _scale(lids[:,:tile.shape[1],3], face, head['id']=='body')
    if sx < 1. or sy < 1.:
        # Reparameterize the chart around each optical centre. Fade the
        # displacement to zero before the eyebrow, bridge and cheek.
        lx, ly, rx, ry, _, _, w, h, _ = face
        y, x = np.indices(tile.shape[:2], dtype='f')
        u, v = x.copy(), y.copy()
        for cx, cy in [(lx,ly), (rx,ry)]:
            dx, dy = x-cx, y-cy
            radius = np.hypot(dx/w, dy/h)
            fade = np.clip((1.60-radius)/.54, 0., 1.) * np.clip((.5*(rx-lx)-abs(dx))/(.32*w),0.,1.)
            fade *= fade*(3.-2.*fade)
            u += dx*(1./sx-1.)*fade
            v += dy*(1./sy-1.)*fade
        tile = cv2.remap(tile, u, v, cv2.INTER_CUBIC)
    if 'portrait' in head or sx < 1. or sy < 1.:
        lids = eyelids(tile, face)
    fitted = atlas.copy()
    fitted[top:bottom,left:right] = tile
    return fitted, lids, [float(sx),float(sy)]
