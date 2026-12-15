"""Estimate standing landmarks from the original character and the reviewed cutouts."""
import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from .motion_reference import DWPoseOpenCV


def _width(mask):
    """Smoothed horizontal coverage in units of the image height."""
    return gaussian_filter1d(mask.sum(axis=1) / len(mask), max(1., .013*len(mask)))


def _band(width, start, end):
    return np.median(width[round(len(width)*start):round(len(width)*end)])


def _garment_error(subject, pixels, mask):
    """Colour error on a sleeveless central patch, over possible garment scales."""
    h, w = mask.shape
    centre = round(np.where(mask)[1].mean())
    radius = min(w//3, round(.28*h))
    patch = slice(max(0, centre-radius), min(w, centre+radius))
    pixels = pixels[:, patch]
    mask = mask[:, patch].astype(np.uint8)
    view = cv2.resize(subject, (round(224*subject.shape[1]/len(subject)), 224),
                      interpolation=cv2.INTER_AREA)[36:208]
    best = np.inf
    for height in range(60, 136, 8):
        width = round(height*pixels.shape[1]/h)
        if width > view.shape[1]:
            break
        template = cv2.resize(pixels, (width, height), interpolation=cv2.INTER_AREA)
        active = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        error = cv2.matchTemplate(view, template, cv2.TM_SQDIFF, mask=active)
        best = min(best, np.sqrt(max(0., error.min()) / (3*active.sum())))
    return best


def _figure(reference, garment, *, paired=False):
    with Image.open(reference) as source:
        source = ImageOps.exif_transpose(source).convert('RGBA')
        source.thumbnail((1536, 2048))
        rgba = np.asarray(source)
    rgb, mask = rgba[:, :, :3], rgba[:, :, 3] >= 128
    if mask.mean() > .985:
        # A solid studio background also gives a usable silhouette. Avoid
        # treating a busy scene or a cropped portrait as a standing figure.
        border = np.vstack((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
        background = np.median(border, axis=0)
        noise = np.percentile(np.max(abs(border-background), axis=1), 87)
        if noise > 48:
            return None
        mask = np.max(abs(rgb-background), axis=2) > max(25, noise)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    figures = []
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if h < max(96, .40*len(rgb)) or w < .12*h or area < .08*h*h:
            continue
        solid = labels[y:y+h, x:x+w] == i
        image = np.where(solid[:, :, None], rgb[y:y+h, x:x+w], np.uint8(247))
        figures.append((image, solid, x) if paired else (image, solid))
    if paired:
        # The documented side/back sheet is ordered horizontally. Components
        # are discovered by top edge, so a taller hairstyle can come first.
        if len(figures) != 2:
            return None
        left, right = sorted(figures, key=lambda item: item[2])
        return dict(side=left[:2], back=right[:2])
    if len(figures) == 1:
        return figures[0]
    if not figures or garment is None:
        return None
    # A costume lineup can show several versions of the same face.
    score = sorted((_garment_error(rgb, *garment), i)
                   for i, (rgb, _) in enumerate(figures))
    if score[0][0] < min(60., .8*score[1][0]):
        return figures[score[0][1]]
    return None


def _compact(solid, pieces):
    # Locate the belly where the single silhouette splits above both feet.
    h, w = solid.shape
    middle = solid[:, w//3:2*w//3]
    # A tapered belly can leave the sides of the middle third empty.
    # Only count a gap with material on both sides of the missing run.
    inner = np.maximum.accumulate(solid, axis=1) & np.maximum.accumulate(solid[:, ::-1], axis=1)[:, ::-1]
    open_rows = (inner[:, w//3:2*w//3] & ~middle).any(axis=1)
    below = max(round(.48*h), _width(solid).argmax())
    gap = gaussian_filter1d(open_rows.astype(float), max(1., h*.01))
    split = np.flatnonzero(gap[below:round(.96*h)] > .5)
    if not split.size:
        return None
    base = (below+split[0])/h
    # The leg and arm cutouts share a drawing scale. Use the same hidden
    # root fractions as register_compact to recover the shoulder-to-tip span.
    hip = base - min(.095, (1-base)*.44)
    arm_height = (1-hip)/.89 * sum(map(len, pieces[2:4]))/sum(map(len, pieces[4:]))
    reach = .875*arm_height
    upper = _width(pieces[0])
    slope = np.gradient(upper)
    start = round(.18*len(upper))
    join = start + slope[start:round(.5*len(upper))].argmax()
    shoulder = base*join/len(upper) + .125*arm_height
    # A round head often widens faster than the shoulders. Align the armless
    # front with the standing outline, then match the extra width to the two
    # arm pieces at their recovered scale. Keep the torso cue for folded arms.
    n, span = round(base*h), round(arm_height*h)
    if 0 < span <= n:
        full = _width(solid)[:n]
        torso = base*np.interp(np.arange(n)/n, np.arange(len(upper))/len(upper), upper)
        crown = slice(round(.10*n), round(.31*n))
        scale = np.median(full[crown]/torso[crown])
        visible = np.maximum(0., full-scale*torso)
        arms = arm_height*sum(np.interp(np.arange(span)/span, np.arange(len(p))/len(p), _width(p))
                              for p in pieces[2:4])
        match = np.correlate(visible, arms, mode='valid')
        top = int(match.argmax())
        score = match[top]
        # At least half the residual energy must agree with the arm profile.
        # Ignore tiny residuals from resampling the torso edge.
        strength = arms @ arms
        candidate = (top+.125*span)/h
        if (score > .1*strength and score**2 >= .5*strength*(visible @ visible)
                and .12 <= candidate < base-.12):
            shoulder = candidate
    if .12 <= shoulder < base-.12 and .08 <= reach <= .62:
        return shoulder, base, reach
    return None


def _standing(image):
    h = len(image)
    pad = round(.04*h)
    query = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), constant_values=247)
    people = DWPoseOpenCV().infer(query, allow_full_frame_inference=True)['observations']
    if len(people) != 1:
        return None
    pose = {p['name']: np.array([p['x']-pad, p['y']-pad])/h
            for p in people[0]['joints'] if p['score'] >= .30}
    if not {'face_8', 'left_hip', 'right_hip', 'left_ankle', 'right_ankle'} <= pose.keys():
        return None
    source_chin = pose['face_8'][1]
    hip = .5*(pose['left_hip'][1]+pose['right_hip'][1])
    ankles = pose['left_ankle'][1], pose['right_ankle'][1]
    if not (.07 < source_chin < .47 and source_chin+.15 < hip < .73
            and hip < min(ankles) and .78 < max(ankles) < 1.04):
        return None
    # Keep the measured head on figures up to four heads tall. Transition
    # continuously to chibi proportions for a six-head or taller subject.
    chin = max(source_chin, np.interp(source_chin, [1/6, 1/4], [.30, .25]))
    return dict(points=pose, chin=chin, hip=hip, ankles=ankles, original=source_chin)


def standing_reference(reference, garment=None):
    """Resolve a standing pose from the selected character, before binding its parts."""
    figure = _figure(reference, garment)
    return figure, _standing(figure[0]) if figure is not None else None


def view_sections(views, chin, *, colours=None):
    """Measure silhouette spans in standing-height units, independent of canvas padding."""
    profiles = {}
    tips = []
    rows = np.linspace(0, 1, 101)
    paired = 'side' in views and views['side'] == views.get('back')
    if paired:
        pair = _figure(views['side'], None, paired=True)
        if not pair:
            return None
    for angle in ('back', 'side'):
        figure = pair[angle] if paired else _figure(views.get(angle, views['front']), None)
        if figure is None:
            return None
        _, mask = figure
        h, w = mask.shape
        span = (w - mask.argmax(axis=1) - mask[:, ::-1].argmax(axis=1)) / h
        # Close-ups have no ankle region. Their paint is still useful, but a
        # shoulder-to-crown crop would give an oversized depth measurement.
        if _band(span, .89, .96) > .38:
            return None
        profiles[angle] = np.interp(rows, np.arange(h)/(h-1), gaussian_filter1d(span, .012*h))
        if colours is not None and 'back' in views:
            tip = _visible_tip(*figure, chin, colours)
            if tip is not None:
                tips.append(tip)
    upper = (rows >= chin*.32) & (rows <= chin*.62)
    ratio = np.median(profiles['side'][upper] / profiles['back'][upper])
    result = dict(headRatio=round(float(np.clip(ratio, .68, 1.08)), 4),
                  width=profiles['back'].round(5).tolist(), depth=profiles['side'].round(5).tolist())
    # A front view can hide the long locks completely. Require both other
    # views to support an extension so a matching skirt cannot set its length.
    if len(tips) == 2:
        result['hairTip'] = round(min(tips), 3)
    return result


def _humanoid(image, solid, outfit, standing):
    h = len(image)
    chin, hip, ankles, source_chin = (standing[k] for k in ('chin','hip','ankles','original'))
    outfit = _width(outfit)
    if _band(outfit, .74, .9) > 1.15*_band(outfit, .15, .30):
        # A flared lower panel ends where the silhouette narrows to the legs.
        narrowing = -np.gradient(_width(solid))
        start = round((hip-.025)*h)
        end = round(min(.92, max(ankles))*h)
        edge = start + narrowing[start:end].argmax()
        if narrowing[edge]*h < 1.:
            return None
        hem_at = edge/h
    else:
        # A jacket ends just below the hip sockets, covering the leg roots.
        hem_at = hip+.05*(1-source_chin)
    hem = chin+(hem_at-source_chin)*(1-chin)/(1-source_chin)
    if chin+.16 <= hem <= .99:
        return chin, hem, source_chin
    return None


def _visible_tip(image, solid, source_chin, colours):
    """Follow hair-coloured regions down from the head, excluding the garment palette."""
    def density(rgb):
        # A smoothed colour histogram tolerates differences in shading
        # between the source and the redrawn parts.
        bins = (rgb // 8) @ np.array([1024, 32, 1])
        hist = np.bincount(bins, minlength=32**3).reshape((32,)*3)
        return gaussian_filter(hist / len(rgb), 1.3)

    height = 400
    size = (round(height*image.shape[1]/len(image)), height)
    pixels = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    visible = cv2.resize(solid.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    index = tuple(np.moveaxis(pixels // 8, 2, 0))
    hair = density(colours[1])[index]
    cloth = density(np.vstack(colours[2:]))[index]
    # A dark outline or a highlight can split a lock into several islands.
    # Join small gaps in the supporting colour mask, but only grow strands
    # from confident hair near the head. Never count filled gaps as paint.
    seeds = (visible != 0) & (hair > 5*cloth) & (hair > .00007)
    visible &= (hair > 1.5*cloth) & (hair > .00007)
    radius = round(.013*height)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    linked = cv2.morphologyEx(visible, cv2.MORPH_CLOSE, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(linked)
    stop = round(height*source_chin)
    roots = set(labels[:stop][seeds[:stop]])
    # A few matching pixels on the collar or a narrow strand draped
    # over the front do not establish the length of the whole back.
    continuous = [i for i, (_, y, _, h, _) in enumerate(stats[1:], 1)
                  if i in roots and y+h > height*(source_chin+.10)]
    if continuous:
        width = _width(visible & np.isin(labels, continuous))
        rows = np.flatnonzero(width > .03)
        if rows.size and rows[-1]/height > source_chin+.10:
            return (rows[-1]+1)/height
    return None


def _hair(chin, pieces, tip):
    if tip is not None:
        return tip
    head, back = map(_width, pieces[:2])
    # Each cutout fills its own cell. Recover relative length by fitting
    # the two skull widths. A short rear view belongs on the head itself.
    face = _band(head, .46, .64)
    if _band(back, .35, .5) >= .8*face:
        return chin
    # Use the narrower crown widths to discount bows and side tufts.
    crown = np.percentile(back[round(.15*len(back)):round(.40*len(back))], 25)
    return float(np.clip(chin*face/crown, chin, 1.))


def estimate(reference, sheet, layout, compact, character=None, *, lined=False):
    """Measure a standing reference. A portrait still supplies hair via the cutouts."""
    mask, boxes = layout
    pieces = [mask[y:end, x:right] for x, y, right, end in boxes]
    standing = colours = None
    if compact:
        figure = _figure(reference, None)
        values = _compact(figure[1], pieces) if figure is not None else None
        if values is None:
            return [.36, .82, .28], 'template', None, None
        source = 'reference'
    else:
        with Image.open(sheet) as atlas:
            pixels = np.asarray(atlas.convert('RGB'))
        tiles = [pixels[y:end, x:right] for x, y, right, end in boxes]
        garment = 0 if character else 2
        figure, standing = standing_reference(reference, (tiles[garment], pieces[garment]))
        body = _humanoid(*figure, pieces[garment], standing) if standing else None
        if character:
            chin, hem, hair = character
            if body:
                fitted, end, _ = body
                hem = chin + (end-fitted)*(1-chin)/(1-fitted)
            return [chin, round(hem, 3), hair], 'reference' if body else 'sheet', None, None
        chin, hem, original = body or (standing['chin'] if standing else .34, .76, None)
        tip = None
        if body:
            colours = [tile[part] for tile, part in zip(tiles, pieces)]
            end = _visible_tip(*figure, original, colours)
            if end is not None:
                tip = chin + (end-original)*(1-chin)/(1-original)
            if lined:
                # The mantle hides the transition from skirt to legs in
                # the silhouette. Find a transverse seam between the hips
                # and ankles, excluding the fabric outside the leg roots.
                image, solid = figure
                h = len(image)
                a,b = sorted(standing['points'][side+'_hip'][0] for side in ('left','right'))
                left = round(h*a)
                band = image[:, left:max(left+1, round(h*b))].astype(float)
                delta = max(1,round(.005*h))
                contrast = np.linalg.norm(band[2*delta:]-band[:-2*delta],axis=2).mean(axis=1)
                contrast = gaussian_filter1d(contrast, delta*.5)
                start = round(h*standing['hip'])
                stop = round(h*min(standing['ankles']))
                seam = (start+np.argmax(contrast[start:stop])+delta)/h
                hem = chin+(seam-original)*(1-chin)/(1-original)
                tip = max(body[1], tip or chin)
        values = (chin, hem, _hair(chin, pieces, tip))
        source = 'reference' if body else 'sheet'
    return [round(float(x), 3) for x in values], source, standing, None if lined else colours
