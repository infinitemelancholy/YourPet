"""Fit a free cloth edge to measured sections and the registered garment paint."""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d


def ease(amount):
    x = np.clip(amount, 0., 1.)
    return x*x*(3.-2.*x)


def _panels(t, rgb):
    """Measure a second layer only when two broad fields meet across the body."""
    rows, cols = rgb.shape[:2]
    upper = np.median(rgb[(t>.25)&(t<.43)].reshape(-1,3), axis=0)
    # Use the centre of the skirt. A long, open coat may cover both sides.
    lower = _lining_sample(t, rgb)
    delta = lower-upper
    contrast = np.linalg.norm(delta)
    if contrast < 50.:
        return np.zeros((rows, cols))
    along = (rgb-upper)@delta/(contrast**2)
    support = gaussian_filter(np.clip(along,0.,1.), (.024*rows,.009*cols), mode=('nearest','wrap'))
    # Narrow buttons and printed motifs do not separate fabric layers.
    field = ease((.71-support)/.39)*ease((t-.22)/.16)[:,None]
    # A bright row of lace at the hem must not extend a coat down over
    # an exposed skirt. Carry only continuous colour through the trim.
    trim = np.searchsorted(t, .89)
    field[trim:] = np.minimum(field[trim:], field[trim-1])
    return gaussian_filter1d(field, .007*cols, axis=1, mode='wrap')


def drape_sections(t, radius, depth, paint, side_depth=None):
    """Return horizontal radii and a periodic fold field in rest-pose units."""
    # Locate the last fitted part of the torso. Loose garments gain volume
    # progressively, while a straight jacket keeps its measured profile.
    waist = np.flatnonzero((t >= .28) & (t <= .64))
    waist = waist[np.argmin(radius[waist])]
    flare = ease((np.median(radius[t > .9])/radius[waist] - 1.06)/.76)
    drop = ease((t-t[waist])/(1.-t[waist]))
    free = flare*drop
    if side_depth is not None:
        # The width of a painted hem collapses in its last rows. Sample
        # the profile above the curve and retain the height registration.
        observed = gaussian_filter1d(side_depth, 2.)
        depth = depth + free*.8*(np.clip(observed, .6*radius, 1.19*radius)-depth)
    else:
        depth = depth + free*.7*(np.maximum(depth, .90*radius)-depth)

    # Interpolate the flared section along a bowed meridian. This rounds
    # the transition to the hem without increasing the reference width.
    bow = flare * (4.*drop*(1.-drop))
    depth = depth + bow*.16*np.maximum(depth[-1]-depth, 0.)
    radius = radius + bow*.18*np.maximum(radius[-1]-radius, 0.)

    # Measure ridges along the hanging fabric, independently around the
    # entire circumference. Broad colour panels should stay smooth.
    light = paint[:, :, :3] @ np.array([.299, .587, .114])
    height, columns = light.shape
    sigma = (.044*height, .009*columns)
    fine = gaussian_filter(light, sigma, mode=('nearest', 'wrap'))
    broad = gaussian_filter1d(fine, .023*columns, axis=1, mode='wrap')
    ridges = np.tanh((fine-broad)/22.)
    ridges -= ridges.mean(axis=1, keepdims=True)
    panel = _panels(t, paint[:,:,:3].astype(float))
    span = np.minimum(radius, depth)
    folds = ridges * (span*(.027+.086*free))[:, None]
    # Seat the lower fabric beneath the facing. Keep the ridge and its
    # return on the same skin so they cannot part during a deep bend.
    relief = panel*(span*(.080+.016*free))[:,None]
    folds += relief - (.025*span*drop)[:,None]
    return radius, depth, folds, free, panel


def cloth_edge(xyz, t, free, folds):
    """Ease the hem back into the opening. Leave the interior unfilled."""
    mid = .5*(xyz[-1]+np.roll(xyz[-1], len(xyz[-1])//2, axis=0))
    radial = xyz[-1]-mid
    radial[:, 1] = 0.
    radius = np.linalg.norm(radial, axis=1)
    outward = radial/radius[:, None]
    # The bottom rises slightly at a pressed-in crease.
    xyz[:, :, 1] += folds*free[:, None]*.19
    edge = xyz[-1]
    thickness = np.median(radius)*.032
    up = np.array([0., -1., 0.])
    rolled = edge - thickness*(.43*outward + .18*up)
    inside = edge + thickness*(.61*up - outward)
    # Follow the meridian back up inside the garment. Using a constant
    # radius here would break through the exterior of a flared coat.
    # Turn the inner shell back up the hanging section. It stops at the
    # waist and stays open, with inward normals and unprinted lining.
    start = np.searchsorted(t, .46)
    ring = np.arange(len(t)-3, start-1, -2)
    lining = xyz[ring] - thickness*1.42*outward
    extra = np.concatenate(([rolled, inside], lining))
    phase = np.r_[1., 1.-.8*thickness/np.ptp(xyz[:, :, 1]), t[ring]]
    return np.concatenate([xyz, extra]), np.r_[t, phase]


def _lining_sample(t, rgb):
    columns = np.arange(rgb.shape[1])
    centre = np.minimum(columns, len(columns)-columns) < .045*len(columns)
    return np.median(rgb[(t>.75)&(t<.9)][:,centre,:3], axis=(0,1))


def lining_colour(t, paint):
    """Use a quiet shade of the actual inner fabric, never reversed decoration."""
    base = _lining_sample(t, paint)
    v = np.linspace(.46,.86,64)
    result = np.full((len(v),2,4),255,np.uint8)
    result[:,:,:3] = (v[:,None,None]*base).round()
    return result
