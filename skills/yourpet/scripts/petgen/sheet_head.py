"""Fit the vault and facial profile in the same rest space as the neck."""

import numpy as np

from .sheet_sections import _align, _span


def shape_head(region, part, height, profile, features, fullness):
    """Keep the front chart registered while bending the temples around the skull."""
    px, py, pz = region['positions'].T
    front = region['front_rgba']
    x, y, w, h = part['placement']
    mid, top, chin, width = part['skull']
    centre = height*part['centerDepth']
    depth = height*part['thickness']
    original = (pz-centre)/depth
    t = (py-top)/(chin-top)
    if features:
        lx, ly, rx, ry, mx, my = features[:6]
        mid = x + (.5*(lx+rx)+.5)*w/front.shape[1]
        eyes = (y+(.5*(ly+ry)+.5)*h/len(front)-top)/(chin-top)
        mouth = (y+(my+.5)*h/len(front)-top)/(chin-top)
        nose = x+(mx+.5)*w/front.shape[1]
    else:
        eyes, mouth, nose = .67, .85, mid

    # Roll the forehead into the crown. Below the temples the rear turns
    # inward while the chin remains in front of the neck, even at the rim.
    dome = np.sqrt(np.clip(1.-((t-.50)/.51)**2, 0., 1.))
    radius = .5*width*np.maximum(.35, dome)
    across = (px-mid)/radius
    radial = np.sqrt(np.maximum(0., 1.-across**2))
    vault = .5*dome
    if profile is not None:
        v = _align(front, profile, 'head', region['uv'][:, 1])
        start, end = _span(profile, v*len(profile)-.5)
        span = end-start
        scale = np.median(span[(t>.35) & (t<.60)])
        vault += .60*np.clip(.5*span/scale-vault, -.06, .06)

    # The mouth, eye sockets and nose move with the painted landmarks.
    # Their positions must not depend on the length of a lock below the jaw.
    gap = mouth-eyes
    band = (t-eyes)/gap
    jaw = np.clip((t-eyes)/(1.-eyes), 0., 1.)
    advance = .26*jaw**3*np.exp(-((px-mid)/(.26*width))**2)
    cheek = .463-.026*np.exp(-(band/.54)**2)-.126*jaw**4
    cheek += .028*np.exp(-((band-.53)/.23)**2-((px-nose)/(.062*width))**2)
    cheek += .006*np.exp(-((band-1.)/.18)**2-((px-nose)/(.13*width))**2)
    blend = np.clip(1.+band*.68, 0., 1.)
    face = vault+blend*(cheek-vault)
    shell = np.where(original>0., face-advance, -vault-advance*.67)
    # Blend back into local strand thickness at the outline. The two halves
    # still meet at a single vertex along every wisp, ear and opening.
    core = np.clip((1.-abs(across))/.26, 0., 1.)*np.clip(fullness/.9, 0., 1.)
    core *= np.clip(abs(original)/.12, 0., 1.)
    core *= np.clip((1.-t)/.025, 0., 1.)
    # The loose ends of a bob frame the jaw. They must not curl under it
    # just because the front view has a few extra rows beside the chin.
    ends = np.clip((t-mouth)/(1.-mouth), 0., 1.)*np.clip((abs(px-mid)/width-.13)/.15, 0., 1.)
    pz[:] = centre+depth*(advance+original+core*(shell*radial-original)-.085*ends**2)


def scalp_projection(x, back, width):
    """Measure the same longitude across the skull and the roots of each lock."""
    longitude = np.arctan2(abs(x), back)
    # Project the crown and the underside of the jaw as discs. Along a
    # ring the linear plus sinusoidal map remains monotone to the temple.
    azimuth = np.minimum(longitude, .71*np.pi)
    radius = np.maximum(.22*width, np.hypot(x, back))
    return x*(.15/np.sinc(azimuth/np.pi)+.08)/radius, longitude


def behind_temple(faces, longitude, v):
    """Keep face and ears visible where the frontal projection still has depth."""
    temple = np.clip((v[faces].mean(axis=1)-.52)/.20, 0., 1.)
    return longitude[faces].mean(axis=1) < (.65+.06*temple)*np.pi


def fit_cap(region, part, height, rear):
    """Register the short rear hair around the same skull as the face."""
    from scipy.ndimage import gaussian_filter1d

    h, w = rear.shape[:2]
    ink = rear[:, :, 3] >= 128
    rows = np.flatnonzero(ink.any(axis=1))
    contour = np.column_stack((ink[rows].argmax(axis=1), w-1-ink[rows, ::-1].argmax(axis=1)))
    # Measure longitude around the skull, not the silhouette of the bangs.
    mid, top, chin, width = part['skull']
    x, y, z = region['positions'].T
    back = part['centerDepth']*height-z
    offset, longitude = scalp_projection(x-mid, back, width)
    across = .5-offset
    base = max(chin, part['placement'][1]+part['placement'][3])
    v = np.clip((y-top)/(base-top), .022, 1.)
    # The last locks at the nape can be narrower than the jaw.
    # Use rows with paint at the centre of the hair mass.
    density = gaussian_filter1d(ink[:, w//4:3*w//4].mean(axis=1), .015*h)
    bottom = np.flatnonzero(density>=.6*density.max())[-1]
    row = v*bottom
    left, right = (np.interp(row, rows, col) for col in
                   gaussian_filter1d(contour.astype(float), .025*w, axis=0).T)
    region['back_uv'] = np.column_stack(((left+across*(right-left)+.5)/w, (row+.5)/h))
    # Keep the face and ear paint on the front, then let the rear
    # drawing take over where the frontal projection collapses.
    faces = region['triangles']
    region['face_material'][:] = behind_temple(faces, longitude, v)
    region['front_uv'] = region['uv']
