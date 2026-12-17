"""Locate a frontal eye pair and mouth on a registered transparent cutout."""

import cv2
import numpy as np
from PIL import Image


def _compact_face(gray, solid):
    """Find two inked eyes and an independent mouth inside the same face."""
    h, w = gray.shape
    best = 0.
    result = None
    # A dark iris and a fine lip can join the surrounding colours at
    # different thresholds. Score complete triples before choosing either.
    for level in (64, 96, 128, 160):
        _, _, stats, _ = cv2.connectedComponentsWithStats((gray < level).astype(np.uint8))
        features = []
        for x, y, width, height, area in stats[1:].tolist():
            cx, cy = x+(width-1)/2, y+(height-1)/2
            if (.15*w < cx < .85*w and cy < .74*h and .02*w <= width <= .25*w
                    and height < .30*w and area > .0006*w*w):
                features.append((cx, cy, width, height, area))
        eyes = [p for p in features if .48 < p[2]/p[3] < 1.7 and p[4] > .33*p[2]*p[3]]
        # Prefer the largest matching irises over glints, freckles or buttons.
        for lx, ly, lw, lh, la in eyes:
            for rx, ry, rw, rh, ra in eyes:
                span = rx-lx
                if not .18*w <= span <= .55*w or abs(ry-ly) > .08*span:
                    continue
                x, y = (lx+rx)/2, (ly+ry)/2
                if abs(x-.5*w) > .09*w or y > .60*h:
                    continue
                if (min(la, ra) < .65*max(la, ra) or min(lw, rw) < .14*span
                        or max(lw, rw) > .72*span or max(lh, rh) > .75*span):
                    continue
                if not solid[round(y), round(x)] or gray[round(y), round(x)] < level:
                    continue
                for mx, my, mw, mh, area in features:
                    if (abs(mx-x) > .12*span or not .14*span < my-y < .75*span
                            or not .1*span < mw < .75*span or mh > 1.1*mw):
                        continue
                    # A broad inked smile can enclose fewer pixels than the
                    # patch of shading just below it. Give its horizontal
                    # extent equal credit for an otherwise complete fit.
                    score = min(la, ra)*min(1., area/(.03*span**2), 2*mw/span)
                    if score > best:
                        best = score
                        result = [round(v) for v in (lx, ly, rx, ry, mx, my, (lw+rw)/4, (lh+rh)/4, mw/2+1)]
    return result


def locate(recipe, compact):
    name = 'body' if compact else 'head'
    crop = next(part['crop'] for part in recipe['parts'] if part['id'] == name)
    with Image.open(recipe['front']) as sheet:
        rgba = np.asarray(sheet.crop(crop).convert('RGBA'))
    gray = cv2.cvtColor(rgba, cv2.COLOR_RGBA2GRAY).astype(np.float32)
    solid = rgba[:, :, 3] >= 128
    gray[~solid] = 255
    if compact:
        face = _compact_face(gray, solid)
        if face:
            return face
    h, w = gray.shape

    # Compare two dark regions with both the bridge and the cheeks. Hair,
    # horns and the outline are often darker than the irises themselves.
    candidates = []
    top, bottom = (.03, .4) if compact else (.43, .84)
    for gap in range(max(12, int(.18*w)), int(.46*w), max(1, w//64)):
        rows = np.arange(int(top*h), min(int(bottom*h), h-round(.4*gap)))
        if not len(rows):
            continue
        centers = np.arange(int(w*.42), int(w*.58))
        y, x = np.ix_(rows, centers)
        left, right = x-gap//2, x+gap//2
        cheek = y+round(.33*gap)
        dark = cv2.boxFilter(gray, -1, (round(.28*gap),)*2)
        light = cv2.boxFilter(gray, -1, (round(.16*gap),)*2)
        bridge = light[y+round(.18*gap), x]
        match = np.minimum(np.minimum(light[cheek, left], bridge)-dark[y, left],
                           np.minimum(light[cheek, right], bridge)-dark[y, right])
        match *= solid[y, left] & solid[y, right] & solid[cheek, left] & solid[cheek, right]
        j, i = np.unravel_index(match.argmax(), match.shape)
        score = match[j, i]
        if score >= 36:
            # Give more weight to a contrast sustained over a wider socket.
            candidates.append((score*np.sqrt(gap), int(centers[i]), int(rows[j]), gap))

    # A high contrast pair can be the fringe. Require a matching lip
    # before accepting the eye spacing. Keep the strongest complete fit.
    for _, cx, cy, span in sorted(candidates, reverse=True):
        face = _refine_face(gray, solid, compact, cx, cy, span)
        if face:
            return face
    return None


def _refine_face(gray, solid, compact, cx, cy, span):
    h = gray.shape[0]
    # Lashes put the darkest band above the iris. Refine each pupil within
    # its own socket so large highlights don't move the entire face.
    cy += round((-.025 if compact else .085)*span)
    yy = round(.07*span)
    if cy <= yy or not solid[cy, cx]:
        return None
    eyes = []
    for x in (cx-span//2, cx+span//2):
        r = round(.27*span)
        band = gray[cy-yy:cy+yy+1, x-r:x+r+1].mean(axis=0)
        weight = np.maximum(0, 180-band)
        if not weight.sum():
            return None
        eyes.append(round(np.average(np.arange(x-r, x+r+1), weights=weight)))
    lx, rx = eyes
    span = rx-lx
    if span < 12:
        return None
    cx = (lx+rx)//2

    # A lip is a short horizontal stroke surrounded by opaque pixels.
    # Keep a margin below it to exclude the far stronger chin contour.
    r = round(.43*span)
    region = gray[:, cx-r:cx+r+1]
    ridge = cv2.GaussianBlur(region, (1, 0), 1, sigmaY=.06*span)-region
    reach = round(.12*span)
    rows = np.arange(cy+round(.26*span), min(cy+round(.8*span), h-reach))
    if not len(rows):
        return None
    response = np.maximum(ridge[rows, r-reach:r+reach+1], 0).mean(axis=1)
    response *= solid[rows+reach, cx] & solid[rows, cx]
    if response.max() < 12:
        return None
    my = int(rows[response.argmax()])
    stroke = ridge[my-round(.06*span):my+round(.03*span)+1].max(axis=0)
    cols = np.flatnonzero(stroke > 18)
    # A fine closed smile often has a bright gap between its two corners.
    # Measure its span separately from the number of inked columns.
    if (len(cols) < span*.075 or np.ptp(cols) < span*.10 or
            cols[0] >= r or cols[-1] <= r):
        return None
    lo, hi = np.percentile(cols, (3, 97))
    mx = cx+round((lo+hi)/2)-r
    if abs(mx-cx) > .10*span:
        return None
    ex, ey = (.21, .24) if compact else (.33, .25)
    return [lx, cy, rx, cy, mx, my, round(ex*span), round(ey*span), round((hi-lo)/2)+2]
