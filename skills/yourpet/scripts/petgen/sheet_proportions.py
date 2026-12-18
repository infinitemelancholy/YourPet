"""Estimate standing landmarks from the original character and the reviewed cutouts."""
import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter, gaussian_filter1d, minimum_filter1d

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


def _figure(reference, garment, *, paired=False, allow_photo=False):
    with Image.open(reference) as source:
        source = ImageOps.exif_transpose(source).convert('RGBA')
        source.thumbnail((1536, 2048))
        rgba = np.asarray(source)
    rgb, mask = rgba[:, :, :3], rgba[:, :, 3] >= 128
    if mask.mean() > .985:
        # Only a front view can use the whole-body detector to separate
        # someone from a textured background. Profiles need a real outline.
        border = np.vstack((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
        background = np.median(border, axis=0)
        error = np.max(abs(border-background), axis=1)
        noise = np.percentile(error, 87)
        # A textured backdrop can be close in colour to a long dress.
        # Thresholding against its median would attach large patches of
        # scenery to the body and move both the crown and the floor.
        if (allow_photo or noise > 48) and (error <= 8).mean() < .60:
            return (rgb, None) if allow_photo else None
        if noise > 48:
            # A tight crop can touch both the top and the bottom. Keep a
            # flat background if it occupies most of the border and corners.
            corners = rgb[[0, -1]][:, [0, -1]]
            if np.max(abs(corners-background)) > 8:
                return (rgb, None) if allow_photo else None
            noise = 0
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


def _compact_base(solid, rgb=None):
    """Find the cleft between the feet, including an angled gap over a shadow."""
    h, w = solid.shape
    # Scan up from the sole line. Enclosed holes, e.g. between an elbow
    # and the chest, cannot establish the length of a leg.
    floor = np.where(solid.any(0), h-solid[::-1].argmax(0), 0)
    soles = minimum_filter1d(floor, max(1, round(.02*h)))
    support = np.minimum(np.maximum.accumulate(soles), np.maximum.accumulate(soles[::-1])[::-1])
    depth = support-floor
    gap = (depth >= max(2, .015*h)) & (floor >= .48*h) & (floor <= .96*h) & (support >= .82*h)
    # Estimate the trunk axis from the thick central mass. A single long
    # ear or tail can offset the centre of the bounding rectangle.
    distance = cv2.distanceTransform(np.pad(solid.astype(np.uint8), 1), cv2.DIST_L2,
                                     cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    centre = np.median(distance[round(.35*h):round(.70*h)].argmax(1))
    offset = abs(np.arange(w)-centre)
    gap &= offset <= .19*h
    # On a circular badge a point below the disc can be a shoe, but
    # the disc itself obscures the root of the leg.
    y, x = np.unravel_index(distance.argmax(), distance.shape)
    radius = distance[y, x]
    if radius > .30*h:
        angles = np.arange(128)*np.pi/64
        rim = 1.025*radius
        row = np.rint(y+rim*np.sin(angles)).astype(int)
        col = np.rint(x+rim*np.cos(angles)).astype(int)
        inside = (row >= 0) & (col >= 0) & (row < h) & (col < w)
        # Arms, ears and a tail can break much of the circle. A third
        # of its circumference matching within 2.5% still obscures depth.
        if solid[row[inside], col[inside]].sum() < 2*len(angles)/3:
            return None
    if not gap.any():
        # In an oblique view the toes can overlap in projection, or join
        # through a cast shadow. Follow the gap between their inner contours
        # up from the sole band even if it bends away from the body axis.
        between = (np.maximum.accumulate(solid, axis=1)
                   & np.maximum.accumulate(solid[:, ::-1], axis=1)[:, ::-1] & ~solid)
        _, _, spaces, _ = cv2.connectedComponentsWithStats(between.astype(np.uint8))
        clefts = [(height, top) for x, top, width, height, _ in spaces[1:]
                  if .48*h <= top and top+height >= .90*h and height >= .06*h
                  and width >= .015*h and abs(x+width/2-centre) <= .19*h]
        if clefts:
            return float(max(clefts)[1]/h)
        if rgb is None:
            return None
        # Touching boots may share only a dark, painted seam.
        # Sample two supported interiors on opposite sides of the body axis.
        sole = round(.94*h)
        span = max(2, round(min(.04*h, np.count_nonzero(solid[sole])/4)))
        start = round(.48*h)
        x = np.arange(span, w-span)
        x = x[offset[x] < span]
        ink = rgb[start:, x].mean(2)
        line = np.zeros_like(ink, bool)
        # The shins may be only half as wide as the soles.
        for step in (span, span//2):
            a, b = (rgb[start:, col].astype(np.int16) for col in (x-step, x+step))
            edge = np.minimum(a.mean(2), b.mean(2)) - ink
            flank = solid[start:, x-step] & solid[start:, x+step]
            line |= flank & (edge > 30) & (abs(a-b).mean(2) < edge)
        line &= solid[start:, x]
        # Require the stroke to reach the sole band to exclude clothing patterns.
        strokes = np.flatnonzero(line[sole-start:].any(0))
        if not len(strokes):
            return None
        # A horizontal cuff can interrupt the vertical stroke at the ankle.
        kernel = np.ones((round(.032*h) | 1, 1), np.uint8)
        joined = cv2.morphologyEx(line.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        candidates = []
        for j in strokes:
            rows = np.flatnonzero(joined[:, j])
            last = rows[-1]
            starts = rows[np.diff(rows, prepend=-2) > 1]
            first = starts[-1]
            if last-first <= span:
                continue
            coverage = line[first:last+1, j].mean()
            if coverage >= .8:
                candidates.append((coverage*(last-first) - .5*offset[x[j]], first))
        # A seam cut off by the search window has no observed root.
        first = max(candidates, default=(0, 0))[1]
        return float((start+first)/h) if first else None
    score = support+np.minimum(depth, .19*h)-.5*offset
    pivot = np.argmax(np.where(gap, score, -np.inf))
    middle = gap & (abs(np.arange(w)-pivot) <= .025*h)
    return float(np.median(floor[middle])/h)


def compact_outline(reference, proportions=None):
    """Measure the continuous body before a cutout sheet is available."""
    figure = _figure(reference, None)
    if figure is None:
        return None
    rgb, mask = figure
    base = _compact_base(mask, rgb)
    if base is None and not proportions:
        return None
    shoulder, end, reach = proportions or (.55*base, base, .32*base)
    width = _width(mask)[:round(end*len(mask))]
    level = shoulder/end
    radius = _band(width, level-.05, level+.05)/2
    return base, (shoulder, end, reach), float(np.percentile(width, 80)), float(radius)


def _compact(solid, pieces, rgb=None):
    h = len(solid)
    base = _compact_base(solid, rgb)
    if base is None:
        return None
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


def _standing(pose):
    if not {'face_8', 'left_hip', 'right_hip'} <= pose.keys():
        return None
    source_chin = pose['face_8'][1]
    hip = .5*(pose['left_hip'][1]+pose['right_hip'][1])
    if not (.07 < source_chin < .47 and source_chin+.15 < hip < .73):
        return None
    # A raised foot can sit above its knee. Measure the neutral legs
    # from the side that reaches the floor, while retaining both hips.
    support = {}
    for side in ('left', 'right'):
        if side+'_ankle' not in pose:
            continue
        ankle = pose[side+'_ankle'][1]
        knee = pose.get(side+'_knee')
        if .78 < ankle < 1.04 and (knee is None or hip < knee[1] < ankle):
            support[side] = ankle
    if not support:
        return None
    if len(support) == 1 or abs(support['left']-support['right']) > .15*(1.-hip):
        side = max(support, key=support.get)
        ankle = support[side]
        knee = pose.get(side+'_knee')
        toes = [pose[side+k][1] for k in ('_heel','_big_toe','_small_toe') if side+k in pose]
        if (knee is None or not .25 < (knee[1]-hip)/(ankle-hip) < .75
                or not toes or max(toes) < max(.87, ankle)):
            return None
        support = {side: ankle}
    # Keep the measured head on figures up to four heads tall. Transition
    # continuously to chibi proportions for a six-head or taller subject.
    chin = max(source_chin, np.interp(source_chin, [1/6, 1/4], [.30, .25]))
    return dict(points=pose, chin=chin, hip=hip, ankles=tuple(support.values()),
                supportSides=tuple(support), original=source_chin)


def _inset_bounds(points, height):
    """Find crown and soles on a printed panel without a person box."""
    if 'face_8' not in points:
        return None
    eyes, soles = [], []
    for side in ('left_', 'right_'):
        chain = [side+j for j in ('eye', 'shoulder', 'hip', 'knee', 'ankle')]
        feet = [points[side+j][1] for j in ('heel', 'big_toe', 'small_toe') if side+j in points]
        if not feet or not set(chain) <= points.keys():
            return None
        eye, shoulder, hip, knee, ankle = [points[j][1] for j in chain]
        if not (eye < shoulder < hip < knee < ankle <= max(feet) <= height):
            return None
        eyes.append(eye)
        soles.append(max(feet))
    eye = np.mean(eyes)
    jaw = points['face_8'][1]-eye
    if jaw <= 0 or min(soles)-eye < .4*height:
        return None
    return max(0, round(eye-1.5*jaw)), min(height, round(max(soles)+.2*jaw))


def standing_reference(reference, garment=None):
    """Resolve a standing pose from the selected character, before binding its parts."""
    figure = _figure(reference, garment, allow_photo=True)
    if figure is None:
        return None, None
    image, solid = figure
    h = len(image)
    pad = round(.04*h)
    query = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), constant_values=247)
    # A detector box around a boot or the lower half of a cutout would
    # discard the face. Use the entire isolated figure in that case.
    panel = solid is None or solid.mean() > .85
    estimator = DWPoseOpenCV()
    people = estimator.infer(query, allow_full_frame_inference=True,
                             min_box_height=(.40 if panel else .60)*h)['observations']
    if len(people) != 1:
        return (None if panel else figure), None
    person = people[0]

    def landmarks(joints, flipped=False):
        mirror = {'left': 'right', 'right': 'left'}
        points = {}
        for joint in joints:
            if joint['score'] < .30:
                continue
            name = joint['name']
            px = joint['x']
            if flipped:
                # Only the middle of the chin is invariant on the face.
                if name.startswith('face_') and name != 'face_8':
                    continue
                side, sep, label = name.partition('_')
                name = mirror.get(side, side) + sep + label
                px = query.shape[1]-1-px
            points[name] = np.array([px-pad, joint['y']-pad])
        return points

    points = landmarks(person['joints'])
    x = y = 0
    if panel:
        if person['inferenceKind'] == 'detected-person':
            x, y, right, bottom = np.maximum(0, np.rint(person['bbox']).astype(int) - pad)
            image = image[y:bottom, x:right]
        else:
            bounds = _inset_bounds(points, h)
            if bounds is None:
                return None, None
            y, bottom = bounds
            image = image[y:bottom]
    height, width = image.shape[:2]
    pose = {name: (p-[x, y])/height for name, p in points.items()}
    standing = _standing(pose)
    if not panel:
        # A tight detection can stop at a raised knee. For an isolated
        # figure, try the entire silhouette once in each orientation.
        # Keep one coherent pose, including the anatomical support side.
        for flipped in (False, True):
            if standing:
                break
            if not flipped and person['inferenceKind'] == 'full-frame-inferred':
                continue
            joints, = estimator.landmarks(cv2.flip(query, 1) if flipped else query, [])
            standing = _standing({name: p/height for name, p in landmarks(joints, flipped).items()})
        return figure, standing
    if standing is None:
        return None, None
    # Segment at a fixed scale after locating the stance. Keep background
    # colours out of the hem and hair measurements.
    scale = min(1., 480/height)
    sample = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    labels = np.full(sample.shape[:2], cv2.GC_PR_BGD, np.uint8)
    size = len(sample)
    paths = []
    for side in ('left', 'right'):
        for chain in [(side+'_eye', 'face_8', side+'_shoulder', side+'_hip', side+'_knee',
                       side+'_ankle', side+'_big_toe'),
                      (side+'_shoulder', side+'_elbow', side+'_wrist')]:
            points = [pose[j] for j in chain if j in pose]
            if len(points) > 1:
                paths.append(np.rint(np.array(points)*size).astype(np.int32))
    for thickness, label in [(.11, cv2.GC_PR_FGD), (.015, cv2.GC_FGD)]:
        cv2.polylines(labels, paths, False, label, max(1, round(size*thickness)))
    cv2.grabCut(sample, labels, None, None, None, 3, cv2.GC_INIT_WITH_MASK)
    solid = cv2.resize(labels & 1, (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
    return (image, solid), standing


def view_sections(views, chin, *, colours=None, source_chin=None):
    """Measure silhouette spans in standing-height units, independent of canvas padding."""
    profiles = {}
    tips = []
    jaw = chin if source_chin is None else source_chin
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
            tip = _visible_tip(*figure, jaw, colours)
            if tip is not None:
                tips.append(tip)
    upper = (rows >= chin*.32) & (rows <= chin*.62)
    ratio = np.median(profiles['side'][upper] / profiles['back'][upper])
    result = dict(headRatio=round(float(np.clip(ratio, .68, 1.08)), 4),
                  width=profiles['back'].round(5).tolist(), depth=profiles['side'].round(5).tolist())
    # A matching vest or hem can extend the colour mask on one view.
    # Locate the tips in the source, then scale the chin-to-tip span once.
    if len(tips) == 2:
        result['hairTip'] = round(chin+(min(tips)-jaw)*(1.-chin)/(1.-jaw), 3)
    return result


def _humanoid(image, solid, outfit, standing):
    h = len(image)
    chin, hip, ankles, source_chin = (standing[k] for k in ('chin','hip','ankles','original'))
    outfit = _width(outfit)
    bust = _band(outfit, .15, .30)
    # A jacket covers the leg roots just below the hip sockets.
    hem_at = hip+.05*(1-source_chin)
    if _band(outfit, .74, .9) > 1.15*bust:
        # A flared lower panel ends where the silhouette narrows to the legs.
        width = _width(solid)
        narrowing = -np.gradient(width)
        start = round((hip-.025)*h)
        end = round(min(.92, max(ankles))*h)
        edge = start + narrowing[start:end].argmax()
        if narrowing[edge]*h < 1.:
            return None
        # A loose top can flare too. Scaling it to the trouser cuffs would
        # make its chest wider than the entire figure, including both arms.
        # Compare the two lengths at the original panel's aspect ratio.
        chest = _band(width, source_chin+.20*(hip-source_chin), source_chin+.65*(hip-source_chin))
        candidate = edge/h
        if candidate <= hem_at or bust*((hem_at+candidate)*.5-source_chin) <= chest:
            hem_at = candidate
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

    # A darker view can map exposed skin to blond hair in RGB. Compare
    # relative channel differences as well, attenuating noise in dark ink.
    def chroma(rgb):
        rgb = rgb.astype(float)
        opponent = (rgb[..., :2]-rgb[..., 1:])/(rgb.mean(axis=-1, keepdims=True)+55.)
        u, v = np.moveaxis(np.clip(np.rint(opponent*42)+32, 0, 63).astype(int), -1, 0)
        return u*64+v

    def tones(rgb):
        counts = np.bincount(chroma(rgb), minlength=64**2)
        return gaussian_filter(counts.reshape(64, 64)/len(rgb), 1.25).ravel()

    height = 400
    size = (round(height*image.shape[1]/len(image)), height)
    pixels = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    visible = cv2.resize(solid.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    index = tuple(np.moveaxis(pixels // 8, 2, 0))
    hair = density(colours[1])[index]
    fabrics = np.vstack(colours[2:])
    cloth = density(fabrics)[index]
    # A dark outline or a highlight can split a lock into several islands.
    # Join small gaps in the supporting colour mask, but only grow strands
    # from confident hair near the head. Never count filled gaps as paint.
    seeds = (visible != 0) & (hair > 5*cloth) & (hair > .00007)
    visible &= (hair > 1.5*cloth) & (hair > .00007)
    visible &= (tones(colours[1]) > tones(fabrics))[chroma(pixels)]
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
        # Fine braids can be only two percent of the figure height
        # after excluding neutral highlights and dark ink.
        rows = np.flatnonzero(width > .02)
        if rows.size and rows[-1]/height > source_chin+.10:
            return (rows[-1]+1)/height
    return None


def _hair(chin, pieces, tip):
    head, back = map(_width, pieces[:2])
    # Compare corresponding sections from crown to cheek. A bob flares at
    # the jaw on both views. Comparing its crown against the front cheeks
    # would stretch the entire rear skull into a curtain of hair.
    ratios = [_band(back, t, t+.15)/_band(head, t, t+.15) for t in (.2, .35, .5)]
    if np.median(ratios) >= .8:
        return chin
    if tip is not None:
        return tip
    # Use the narrower crown widths to discount bows and side tufts.
    face = _band(head, .46, .64)
    crown = np.percentile(back[round(.15*len(back)):round(.40*len(back))], 25)
    return float(np.clip(chin*face/crown, chin, 1.))


def estimate(reference, sheet, layout, compact, character=None, *, lined=False):
    """Measure a standing reference. A portrait still supplies hair via the cutouts."""
    mask, boxes = layout
    pieces = [mask[y:end, x:right] for x, y, right, end in boxes]
    standing = colours = None
    if compact:
        figure = _figure(reference, None)
        values = _compact(figure[1], pieces, figure[0]) if figure is not None else None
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
        hair = tip if lined and body else _hair(chin, pieces, tip)
        if hair == chin:
            # A matching garment colour cannot extend a cropped rear view.
            colours = None
        values = (chin, hem, hair)
        source = 'reference' if body else 'sheet'
    return [round(float(x), 3) for x in values], source, standing, None if lined else colours
