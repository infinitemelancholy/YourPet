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
