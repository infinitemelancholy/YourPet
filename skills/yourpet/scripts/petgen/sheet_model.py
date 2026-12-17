"""Build articulated volumes from the transparent parts of one character."""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label

from .project import write_json
from .sheet_rig import check_compact, check_landmarks, compact_skeleton, humanoid_skeleton, seat_collar


def outer_texture(reference, region=None, *, with_origin=False):
    """Preserve the uploaded pixels on the outside of a lined garment."""
    from PIL import ImageOps
    from scipy.ndimage import binary_fill_holes

    with Image.open(reference) as image:
        cloth = np.array(ImageOps.exif_transpose(image).convert('RGBA'))
    if region is not None:
        import cv2
        outline = np.asarray(region, dtype=float)
        if (outline.ndim != 2 or outline.shape[1] != 2 or len(outline) < 3
                or not ((outline >= 0) & (outline < cloth.shape[1::-1])).all()):
            raise ValueError('Use at least three [x, y] points inside the rear reference')
        mask = np.zeros(cloth.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [outline.astype(np.int32)], 255)
        cloth[:, :, 3] &= mask
    elif cloth[:, :, 3].min() == 255:
        # The exterior can also be photographed alone on a plain backdrop.
        # Only remove background connected to the frame, preserving white
        # embroidery and other details inside the outline.
        rgb = cloth[:, :, :3]
        border = np.vstack((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
        delta = np.max(np.abs(rgb - np.median(border, axis=0)), axis=2)
        mask = binary_fill_holes(delta > 12)
        if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
            raise ValueError('Supply the isolated outer layer with transparency or a plain border')
        cloth[:, :, 3] = mask.astype(np.uint8)*255
    y, x = np.where(cloth[:, :, 3] >= 128)
    if not len(y):
        raise ValueError('The outer layer has no visible cloth')
    tile = cloth[y.min():y.max()+1, x.min():x.max()+1]
    return (tile, x.min(), y.min()) if with_origin else tile


def outer_chart(cloth):
    """Unwrap each visible row before interpolation across triangle interiors."""
    mask = cloth[:, :, 3] >= 128
    counts = mask.sum(axis=1)
    counts = counts[counts > 0]
    ends = counts.cumsum()
    # Folded hems can expose the lining between two visible runs. Keep
    # every sample inside the selected fabric, including triangle interiors.
    samples = np.linspace(ends-counts, ends-1, mask.shape[1], axis=1).round().astype(int)
    return cloth[mask][samples]


def cutouts(sheet, top_count=4, bottom_count=4, *, optional_head=False):
    with Image.open(sheet) as image:
        if 'A' not in image.getbands():
            raise ValueError('The cutout sheet needs transparent space around the pieces')
        mask = np.asarray(image.getchannel('A')) >= 128
    labels, _ = label(mask, structure=np.ones((3, 3)))
    counts = np.bincount(labels.ravel())
    # An isolated speck is not a new limb. Require an unambiguous two-row layout.
    pieces = []
    for number, box in enumerate(find_objects(labels), 1):
        if counts[number] < mask.size * .0015:
            continue
        y, x = box
        pieces.append([x.start, y.start, x.stop, y.stop])
    if optional_head and len(pieces) == top_count+bottom_count-1:
        top_count -= 1
    if len(pieces) != top_count+bottom_count:
        raise ValueError(f'Expected {top_count+bottom_count} separated cutouts, found {len(pieces)}. Review the transparent sheet')
    pieces.sort(key=lambda b: b[1] + b[3])
    if max(b[3] for b in pieces[:top_count]) > min(b[1] for b in pieces[top_count:]):
        raise ValueError('The body row overlaps the limb row')
    ordered = []
    for row in (pieces[:top_count], pieces[top_count:]):
        row.sort()
        if any(a[2] > b[0] for a, b in zip(row, row[1:])):
            raise ValueError('The cutouts in a row need separate columns')
        ordered.extend(row)
    return mask, ordered


def register(sheet, output, *, chin=.34, hem=.76, hair=.64, layout=None, profiles=None, standing=None,
             identity=None, workspace=None, sections=None, rig=None, outer=None, region=None, attachment=None, views=None):
    """Use normalized top-to-sole landmarks, independent of the sheet's cell sizes."""
    check_landmarks(chin, hem, hair)
    sheet = Path(sheet).resolve()
    mask, boxes = layout or cutouts(sheet, 2 if identity else 4)
    front, rear, *limbs = boxes[-6:]
    profiles_by_part = {}
    if profiles:
        _, sides = cutouts(profiles, 2, 2, optional_head=bool(identity))
        garment, sleeve, boot = sides[-3:]
        profiles_by_part = dict(outfit=garment, leftArm=sleeve, rightArm=sleeve,
                                leftLeg=boot, rightLeg=boot)
        if not identity:
            profiles_by_part['head'] = sides[0]
    # Use the central run of the head and garment, excluding projecting ears and tails.
    def section(box, at):
        x, y, end, bottom = box
        scan = mask[y + int((bottom-y)*at), x:end]
        starts, ends = np.flatnonzero(np.diff(np.r_[False, scan, False])).reshape(-1, 2).T
        index = np.argmax(ends-starts)
        return (starts[index]+ends[index]-1)/2, ends[index]-starts[index]

    def span(box):
        return box[3]-box[1]

    fixed = identity or rig
    joints = fixed['joints'] if fixed else humanoid_skeleton(chin, standing)
    center,hip = joints['hips'][:2]
    top = joints['neck'][1]-12.
    shoulder = joints['leftUpperArm'][1]
    reach = joints['leftHand'][1]-shoulder
    half = joints['leftUpperArm'][0]-center+8.
    socket_depth = joints['leftUpperArm'][2]
    bust_x, bust = section(front, .22)
    # For a portrait there are no observed shoulders. Allow a flared skirt
    # to set arm clearance on the template. A one-sided tail cannot do so.
    cuff = shoulder+.85*reach
    if standing is None and not fixed and cuff < hem*1000:
        mid, width = section(front, (cuff-top)/(hem*1000-top))
        flare = (width/2-abs(mid-bust_x))*2*half/bust
        socket_depth += np.clip(.25*(flare-(half-8+.31*(cuff-shoulder))), 0., .04*reach)
        for side in ('right', 'left'):
            for bone in ('UpperArm', 'LowerArm', 'Hand'):
                joints[side+bone][2] = socket_depth
    if identity:
        from .wardrobe import shared_parts
        shared = shared_parts(workspace, identity)
    else:
        head, locks = boxes[:2]
        # Hair tips beside the face may extend below the centre of the chin.
        head_x, face_width = section(head, .55)
        patch = mask[head[1]:head[3], head[0]:head[2]]
        chin_px = np.flatnonzero(patch[:, int(head_x)])[-1] + 1
        scale = 1000 * chin / chin_px
        face = np.clip(face_width*scale, .78*1000*chin, min(405., 1.07*1000*chin))
    foot_x = joints['leftFoot'][0]-center
    parts = []

    def solid(name, box, bones, x, y, w, h, depth, thickness, *, back=None, profile=None, **extra):
        part = dict(id=name, bones=bones, surface='cutout', png=str(sheet), crop=box,
                    placement=[x,y,w,h], centerDepth=depth/1000, thickness=thickness/1000)
        if back:
            part['rearCrop'] = back
        if name in profiles_by_part:
            part.update(sidePng=str(Path(profiles).resolve()), sideCrop=profiles_by_part[name])
        if profile:
            part['depthProfile'] = profile
            part['fitSections'] = name != 'hair'
        part.update(extra)
        parts.append(part)
        return part

    with Image.open(sheet) as image:
        atlas = np.asarray(image.convert('RGBA'))
    for i, (side, sign) in enumerate((('right', -1), ('left', 1))):
        leg = [side+bone for bone in ('UpperLeg', 'LowerLeg', 'Foot', 'Toes')]
        x = joints[leg[0]][0]
        leg_width = min(foot_x*1.96, (1000-hip)*(limbs[i+2][2]-limbs[i+2][0])/span(limbs[i+2]))
        solid(side+'Leg', limbs[i+2], leg, x-leg_width/2, hip-15, leg_width, 1015-hip,
              0., leg_width*.94, profile=[[0,0,1],[.78,0,.86],[.94,.018,1.45],[1,.017,1.32]])

        arm = [side+bone for bone in ('UpperArm', 'LowerArm', 'Hand')]
        box = limbs[i]
        # Find the wrist from the narrow section between cuff and finger fan.
        # Keep the actual cuff paint and use the lower hand for its colour.
        x0, y0, x1, y1 = box
        tile = atlas[y0:y1, x0:x1]
        pixels = tile[int(.79*len(tile)):int(.94*len(tile))]
        # Ink between the fingertips can cover most of a small painted hand.
        # Sample the lit part of the palm before applying joint shading.
        skin = np.percentile(pixels[pixels[:, :, 3] >= 128, :3], 67, axis=0)
        opaque = mask[y0:y1, x0:x1]
        rows = np.arange(int(.70*len(tile)), int(.85*len(tile)))
        painted = (np.linalg.norm(tile[rows, :, :3]-skin, axis=2)<60) & opaque[rows]
        widths = opaque[rows].sum(axis=1)
        skin_share = painted.sum(axis=1)/widths
        quality = widths/len(tile) + .46*abs(rows/len(tile)-.78) + .12*(1.-skin_share)
        edge = quality.argmin()
        if identity:
            # A different drawing can leave a strip of its own hand under
            # the cuff. End a long sleeve at the transition to exposed skin.
            cloth = np.flatnonzero(skin_share[:edge] < .25)
            if len(cloth) and skin_share[edge] > .6:
                edge = cloth[-1]
        end_row = int(rows[edge])
        at = (end_row+.5)/len(tile)
        start, end = section(box, .12)[0], section(box, at)[0]
        arm_h = (reach+17)/at
        sx = np.clip(arm_h/span(box), .45, .93)
        arm_w = sx*(box[2]-box[0])
        x = joints[arm[0]][0]
        wrist = x + (end-start)*sx
        cutoff = end_row+1
        sleeve = solid(side+'Arm', [x0,y0,x1,y0+cutoff], arm[:2], x-start*sx, shoulder-17, arm_w,
                       arm_h*cutoff/len(tile), socket_depth, half*.72,
                       profile=[[0,0,1],[.79,0,.86],[1,0,.58]])
        # The drawing can be inclined differently in each outfit. Fit it
        # between the two sockets, without moving either joint.
        sleeve['wristShift'] = joints[arm[2]][0] - wrist
        if identity:
            parts.append(shared[side+'Palm'])
            continue
        if rig:
            parts.append(dict(id=side+'Palm', bones=arm[1:], surface='hand', png=str(sheet),
                              handForm=rig['hands'][side+'Palm']))
            continue
        length = np.clip(arm_h*(1.-at), .204*reach, .31*reach)
        width = np.clip(sx*np.percentile(opaque[cutoff:].sum(axis=1), 75), .57*length, .79*length)
        base = np.array(joints[arm[2]])
        axis = base-joints[arm[1]]
        tip = base+axis*length/np.linalg.norm(axis)
        parts.append(dict(id=side+'Palm', bones=arm[1:], surface='hand', png=str(sheet),
                          handForm=dict(wrist=arm[2], tip=tip.tolist(), palmWidth=width,
                                        thumbSide=-sign, skin=skin.tolist(), articulated=True)))

    sx = 2*half/bust
    outfit = solid('outfit', front, ['hips','spine','chest','upperChest'], center-bust_x*sx, top,
                   sx*(front[2]-front[0]), hem*1000-top, 0., half*2.08, back=rear,
                   profile=[[0,0,.91],[.27,0,.83],[.65,0,1.02],[1,0,1.42]], sleeveClearance=True)
    if attachment is not None:
        outfit['separateExtension'] = True
        parts.append(dict(id='rearAttachment', surface='rearAttachment', bones=['hips'], outlines=attachment,
                          backPng=views['back'], sidePng=views['side']))
    skin = np.mean([p['handForm']['skin'] for p in parts if 'handForm' in p], axis=0)
    parts.append(dict(id='neck', surface='neck', bones=['upperChest','neck','head'], skin=skin.tolist()))
    if identity:
        parts.extend(p for name, p in shared.items() if name in ('head', 'hair'))
        recipe = dict(front=shared['head']['png'], imageSize=identity['imageSize'], heightPixels=1000,
                      groundY=1000, joints=joints, parts=parts)
        write_json(output, recipe)
        return recipe
    # A cropped haircut has a single skull. Its rear view belongs on the
    # other side of that solid, or the ears and nape appear twice in profile.
    # For longer hair, align the two crowns before mapping the head's back.
    def crown_top(box):
        x, y, end, bottom = box
        width = mask[y:bottom, x:end].sum(axis=1)
        return int(np.flatnonzero(width > width.max()*.30)[0])

    offset = min(crown_top(head)*scale, 1000*chin*.3)
    start = crown_top(locks)
    if offset > 1000*chin*.065:
        locks = [locks[0], locks[1]+start, *locks[2:]]
    else:
        offset = 4.
    head_height = scale*span(head)
    hair_height = hair*1000 - offset
    long_hair = hair > chin
    if outer and not long_hair:
        raise ValueError('Set the tip of the lined layer below the chin in --proportions')
    rear_head = locks
    nape = None
    if long_hair:
        fraction = min(1., (head_height-offset)/hair_height)
        cap = round(span(locks)*fraction)
        # Below a braided crown, the two outer edges may enclose empty air.
        # Find a sustained central opening with hair on both sides. A curl
        # or a narrow hole inside the crown should not shorten the skull.
        x, y, end, bottom = locks
        back = mask[y:bottom, x:end]
        crown_x, crown = section(locks, min(.4, .42*fraction))
        lo, hi = round(crown_x-.07*crown), round(crown_x+.07*crown)+1
        split = ((back[:, lo:hi].mean(axis=1) < .5)
                 & (back[:, :lo].sum(axis=1) > .08*crown)
                 & (back[:, hi:].sum(axis=1) > .08*crown))
        runs = np.flatnonzero(np.diff(np.r_[False, split, False])).reshape(-1, 2)
        for first, last in runs:
            if .42*cap < first < cap and last-first > .12*cap:
                cap = int(first)
                nape = [cap/span(locks), max(cap/span(locks), .86*fraction)]
                break
        rear_head = [*locks[:3], y+cap]
    sx = face/face_width
    # A back drawing may include a hood or loose locks. Limit their effect
    # on the skull with the distance from the base of the crest to the jaw.
    crown_height = 1000*chin-offset
    depth = max(.5*(face+crown_height), .96*face, .92*1000*chin)
    measured = depth
    if sections:
        measured = np.clip(face*sections['headRatio'], .91*depth, 1.10*depth)
    skull = solid('head', head, ['head'], center-head_x*sx, 0., (head[2]-head[0])*sx, head_height,
                  .46*depth-.5*measured, measured, back=rear_head,
                  skull=[center, offset, 1000*chin, face])
    if long_hair:
        crown_x, crown = section(locks, .55*nape[0] if nape else min(.49, chin*.55/hair))
        sx = min(face*1.08/crown, face*2.30/(locks[2]-locks[0]))
        strands = solid('hair', locks, ['head', 'upperChest'], center-crown_x*sx, offset, (locks[2]-locks[0])*sx,
                        hair_height, -face*.23, face*.48,
                        profile=[[0,.05,.65],[.32,0,1],[.7,-.045,.63],[1,-.048,.4]])
        strands['drapeOver'] = 'outfit'
        if sections:
            strands['viewSections'] = dict(sections, crownDepth=(measured-depth)/1000)
        if nape:
            strands['nape'] = nape
        # Continue the illustrated crown across the temple seam even if
        # the hair hangs in one continuous sheet below the neck.
        chart = dict(crop=rear_head, top=offset, height=hair_height*(nape[1] if nape else fraction),
                     center=[center, skull['centerDepth']*1000])
        strands['crown'] = skull['crown'] = chart
        if outer:
            chart['fullHeight'] = hair_height
            strands['outerPng'] = skull['outerPng'] = str(Path(outer).resolve())
            if region is not None:
                strands['outerRegion'] = skull['outerRegion'] = region
    recipe = dict(front=str(sheet), imageSize=list(mask.shape[::-1]), heightPixels=1000,
                  groundY=1000, joints=joints, parts=parts)
    write_json(output, recipe)
    return recipe


def register_compact(sheet, output, shoulder=.36, base=.82, reach=.28, *, layout=None):
    """Fit an uninterrupted head and belly, with the limb roots buried in the silhouette."""
    check_compact(shoulder, base, reach)
    sheet = Path(sheet).resolve()
    mask, (front, rear, *limbs) = layout or cutouts(sheet, top_count=2)
    shoulder, base, reach = 1000*shoulder, 1000*base, 1000*reach
    width = base * (front[2]-front[0])/(front[3]-front[1])
    center = 500.
    scan = mask[front[1]+round(shoulder/base*(front[3]-front[1])), front[0]:front[2]]
    radius = width * scan.sum() / (2*len(scan))
    joints = compact_skeleton(shoulder, base, reach, width, radius)
    hip = joints['hips'][1]
    parts = []

    def place(name, box, bones, x, y, w, h, depth, thickness, **extra):
        parts.append(dict(id=name, bones=bones, surface='cutout', png=str(sheet), crop=box,
                          placement=[x,y,w,h], centerDepth=depth/1000, thickness=thickness/1000, **extra))

    # Carry the complete face on the upper chest. Reusing a human neck for
    # this shape would stretch or fold the eyes during a head turn.
    place('body', front, ['hips', 'spine', 'chest', 'upperChest'], center-width/2, 0.,
          width, base, 0., width*.94, rearCrop=rear, sleeveClearance=True)
    for i, (side, sign) in enumerate((('right', -1), ('left', 1))):
        arm = [side+k for k in ('UpperArm','LowerArm','Hand')]
        box = limbs[i]
        arm_h = reach/.875
        arm_w = min(width*.32, arm_h*(box[2]-box[0])/(box[3]-box[1]))
        def axis(at):
            row = mask[box[1]+int(at*(box[3]-box[1])), box[0]:box[2]]
            return (np.flatnonzero(row).mean()+.5)/len(row)*arm_w
        socket, _, z = joints[arm[0]]
        # Thick sleeves need space for the elbow to swing clear of the
        # body. The cap spans this distance back to the clavicle in bind space.
        upper_length = arm_h*(.4375-.125)
        clearance = np.clip(.5*arm_w-.6*upper_length, 0., .25*arm_w)
        x = socket + sign*clearance - axis(.125)
        y = shoulder - arm_h*.125
        for name, at in zip(arm, (.125,.4375,.75)):
            joints[name][0] = x+axis(at)
        place(side+'Arm', box, arm, x, y, arm_w, arm_h, z, arm_w*.84,
              sleeveOffset=clearance,
              depthProfile=[[0,0,1],[.63,0,.84],[.84,.006,.52],[1,.006,.4]])
        leg = [side+k for k in ('UpperLeg','LowerLeg','Foot','Toes')]
        box = limbs[i+2]
        h = (1000-hip)/.89
        w = min(width*.36, h*(box[2]-box[0])/(box[3]-box[1]))
        x = center + sign*max(w*.52, abs(joints[leg[0]][0]-center))
        y = 1000-h
        for name in leg:
            joints[name][0] = x
        place(side+'Leg', box, leg, x-w/2, y, w, h, 0., w,
              depthProfile=[[0,0,1],[.7,0,.8],[.8,0,.86],[.94,h*.000095,1.36],[1,h*.000095,1.35]])
    recipe = dict(front=str(sheet), imageSize=list(mask.shape[::-1]), heightPixels=1000,
                  groundY=1000, joints=joints, parts=parts)
    write_json(output, recipe)
    return recipe


def _wrap_rear(region, part, height, across, left, right, row):
    """Carry the rear view around the sides of the head or garment."""
    rear = region['back_rgba']
    span = right-left
    gap = np.minimum(across, 1-across)
    # The front projection barely changes at the rim. Map the outer arc
    # by depth and transition to the registered rear at the centre.
    depth = (part['centerDepth']-region['positions'][:, 2]/height)/part['thickness']
    side = .06 + .14*np.clip((depth+.18)/.57, 0, 1)
    col = left + np.where(across > .5, side, 1-side)*span
    solid = rear[row.round().astype(int), col.round().astype(int), 3] >= 128
    wrap = (gap < .20) & (span > .19*rear.shape[1]) & solid
    uv = region['back_uv']
    blend = np.clip((.20-gap)/.08, 0, 1)
    uv[wrap, 0] += blend[wrap]*((col[wrap]+.5)/rear.shape[1]-uv[wrap, 0])
    triangles = region['triangles']
    into_front = (depth[triangles].mean(axis=1) >= -.18) & (gap[triangles].max(axis=1) < .10)
    region['face_material'][into_front & wrap[triangles].all(axis=1)] = 1


def blend_crown_normals(head, hair, chart):
    """Soften the join between two back surfaces without welding their skins."""
    from scipy.spatial import cKDTree

    # Only the outer layers share paint. The front, lining and stray curls
    # retain their own contours even when very close to the scalp.
    surfaces = []
    for layer in (head, hair):
        ids = np.unique(layer['triangles'][layer['face_material'] == 1])
        surfaces.append((ids, layer['positions'][ids], layer['normals'][ids]))
    reach = .08*chart['height']
    for i, layer in enumerate((head, hair)):
        ids, pos, normal = surfaces[i]
        _, other, facing = surfaces[1-i]
        distance, nearest = cKDTree(other).query(pos, distance_upper_bound=reach)
        nearby = np.flatnonzero(distance < reach)
        n = normal[nearby]
        m = facing[nearest[nearby]]
        # Folded surfaces facing in opposite directions are separate layers.
        weight = .5*(1.-(distance[nearby]/reach)**2)**2
        weight *= (n*m).sum(axis=1) > 0
        # Binding normalizes the result after applying the rest transform.
        layer['normals'][ids[nearby]] = n + weight[:, None]*(m-n)


def _crown_uv(region, atlas, part):
    """Wrap the connected crown around both solids in the same coordinates."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter1d
    from .sheet_head import behind_temple, scalp_projection

    chart = part['crown']
    x, y, end, bottom = chart['crop']
    paint = atlas[y:bottom, x:end]
    h, w = paint.shape[:2]
    ink = paint[:, :, 3] >= 128
    rows = np.flatnonzero(ink.any(axis=1))
    px, py, pz = region['positions'].T
    cx, cz = chart['center']
    offset, angle = scalp_projection(px-cx, cz-pz, chart['height'])
    across = .5+offset
    v = (py-chart['top'])/chart['height']
    # Project the scalp and hanging hair at the same longitude and
    # height along the curved intersection of the two solids.
    row = np.clip(v*h-.5, 0, h-1)
    edges = np.column_stack((ink[rows].argmax(axis=1), w-1-ink[rows, ::-1].argmax(axis=1)))
    left, right = (np.interp(row, rows, col) for col in gaussian_filter1d(
        edges.astype(float), .025*w, axis=0).T)
    uv = np.column_stack(((left+across*(right-left)+.5)/w, (row+.5)/region['back_rgba'].shape[0]))
    if part['id'] == 'head':
        if 'outerPng' not in part:
            # Tufts above the shared chart and forward-facing details
            # such as bows still have usable paint in the front view.
            faces = region['triangles']
            frontal = region['normals'][faces, 2].mean(axis=1) > .6
            shared = v[faces].mean(axis=1) >= 0.
            region['face_material'][:] = behind_temple(faces, angle, v) & shared & ~frontal
        region['back_uv'] = uv
    else:
        # Follow each side of the parting independently. Using the full
        # row across both locks would paint the gap onto their sides.
        mask = region['front_rgba'][:, :, 3] >= 128
        u, t = region['uv'].T
        ix, iy = np.clip((region['uv']*mask.shape[::-1]).astype(int), 0, np.array(mask.shape[::-1])-1).T
        grid = np.arange(w)
        split = int((cx-part['placement'][0])*w/part['placement'][2])
        # Work on the contiguous painted run of each vertex. A curl may
        # cross the same row several times on the same side of the head.
        near = distance_transform_edt(~mask, return_distances=False, return_indices=True)
        iy, ix = near[:, iy, ix]
        start = np.maximum.accumulate(np.where(mask, -1, grid), axis=1)[iy, ix]+1
        end = np.minimum.accumulate(np.where(mask, w, grid)[:, ::-1], axis=1)[iy, w-1-ix]-1
        start = np.where(ix < split, start, np.maximum(split, start))
        end = np.where(ix >= split, end, np.minimum(split-1, end))
        radius = np.maximum(1., (end-start+1)/2)
        mid = (start+end)*.5
        local = np.clip((u*w-.5-mid)/radius, -1, 1)
        # The inner face clears the cheek first. Keep the outer face in
        # the skull's chart down to the nape, then follow the painted locks.
        # Blending at vertices avoids a horizontal seam across whole faces.
        uv[:, 1] = t
        if 'outerPng' not in part:
            for face, start_v in (('front_uv', .65), ('back_uv', .91)):
                blend = np.clip((v-start_v)/.32, 0, 1)
                region[face] = uv + (blend**2*(3-2*blend))[:, None]*(region['uv']-uv)
        triangles = region['triangles']
        # The two faces share their rim. In profile use depth across
        # each lock, keeping a narrow ink outline off the broad side.
        _, pair = np.unique(region['uv'], axis=0, return_inverse=True)
        pair = pair.ravel()
        depth = pz-(np.bincount(pair, pz)/np.bincount(pair))[pair]
        scale = part['placement'][2]/w
        side = (mid+np.clip(depth/scale, -.7*radius, .7*radius)+.5)/w
        region['side_uv'] = np.column_stack((side, t))
        region['side_rgba'] = region['front_rgba']
        region['classified_views'] = True
        # Only reproject the steep sides. The front and back already carry
        # the correct illustration, including small openings between locks.
        outer = ((np.abs(local[triangles].mean(axis=1)) > .55) & (v[triangles].mean(axis=1) > 1)
                 & (np.abs(region['normals'][triangles, 2]).mean(axis=1) < .48))
        region['face_material'][outer] = 2


def _rim_paint(texture):
    """Extend interior paint across the outline before wrapping a solid."""
    import cv2
    from scipy.ndimage import distance_transform_edt, maximum_filter

    mask = texture[:, :, 3] >= 160
    distance = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    # The inner edge of an ink stroke follows the silhouette. Find the
    # strongest colour transition shared by pixels at the same depth.
    # Skip the alpha boundary and stop before unrelated interior details.
    gradient = cv2.morphologyEx(texture[:, :, :3], cv2.MORPH_GRADIENT,
                                np.ones((3, 3), np.uint8)).max(axis=2)
    band = (distance >= 2.) & (distance <= max(5, .065*min(mask.shape)))
    depth = np.rint(distance[band]).astype(int)
    energy = np.bincount(depth, weights=gradient[band], minlength=1) / np.maximum(
        1, np.bincount(depth, minlength=1))
    margin = int(energy.argmax()) + 2
    # A narrow tip keeps its own centre colour even when it is thinner
    # than the stroke on the main body.
    local = maximum_filter(distance, 2*margin+1)
    core = mask & (distance >= np.minimum(margin, local))
    near = distance_transform_edt(~core, return_distances=False, return_indices=True)
    return texture[tuple(near)], distance


def _shade_rim(region, tile, part, height):
    """Sample the two sides of a cutout independently, using the paint just inside its outline."""
    from scipy.ndimage import gaussian_filter1d, median_filter

    h, w = tile.shape[:2]
    solid = tile[:, :, 3] >= 128
    count = solid.sum(axis=1)
    rows = np.flatnonzero(count)
    ranked = np.nonzero(solid)[1]
    start = np.cumsum(count)-count
    # Rank opaque samples only, skipping transparent gaps between fingers.
    fractions = np.linspace(.045, .17, 13)
    index = np.rint((count[rows, None]-1)*np.r_[fractions, 1-fractions]).astype(int)
    x = ranked[start[rows, None]+index]
    rgb = region['front_rgba'][rows[:, None], x, :3].reshape(len(rows), 2, -1, 3)
    colour = np.median(rgb, axis=2)
    colour = median_filter(colour, (max(3, (h//33) | 1), 1, 1))
    colour = gaussian_filter1d(colour, .008*h, axis=0)
    # Two narrow strips use depth for U, and the original row for V.
    light = 1.-.08*np.sin(np.linspace(0, np.pi, 16))
    chart = np.full((len(rows), 32, 4), 255, dtype=np.uint8)
    chart[:, :, :3] = (colour[:, :, None, :]*light[:, None]).reshape(len(rows), 32, 3)
    u, v = (region['uv']*(w,h)-.5).T
    left = np.interp(v, rows, solid[rows].argmax(axis=1))
    right = w-1-np.interp(v, rows, solid[rows, ::-1].argmax(axis=1))
    t = (u-left)/np.maximum(1., right-left)
    edge = np.minimum(t, 1-t)
    tri = region['triangles']
    # Preserve separate strands and fingers. Do not span two islands.
    runs = np.count_nonzero(np.diff(np.pad(solid, ((0, 0), (1, 1))), axis=1), axis=1)
    connected = runs[np.clip(np.rint(v).astype(int), 0, h-1)] == 2
    outer = (edge[tri].mean(axis=1) < .04) & connected[tri].all(axis=1)
    region['face_material'][outer] = 2
    depth = (part['centerDepth']-region['positions'][:, 2]/height)/part['thickness']
    column = np.where(t < .5, 0, 16)+np.clip(.5+depth*1.6, 0, 1)*15
    row = np.interp(v, rows, np.arange(len(rows)))
    region.update(side_uv=(np.column_stack((column, row))+.5)/(32, len(rows)),
                  side_rgba=chart, classified_views=True)


def volume(atlas, part, height, rest=None, relief=None, side_atlas=None, features=None, owners=None, outer=None,
           *, defer_wrap=False):
    """Return a painted volume, or defer its chart until assembly finishes draping."""
    from scipy.ndimage import distance_transform_edt
    from .image_volume import build_layer_volume, _normals

    x0, y0, x1, y1 = part['crop']
    tile = atlas[y0:y1, x0:x1]
    x, y, w, h = part['placement']
    if part['id'] == 'outfit' and part.get('fitSections'):
        from .sheet_garment import garment
        x0,y0,x1,y1 = part['rearCrop']
        return garment(tile,atlas[y0:y1,x0:x1],side_atlas,part,height,rest)
    # Budget triangles in model space. A skirt or a long lock can cover
    # twice the height of an arm even if both fill an identical atlas cell.
    samples = np.clip(max(w, h)*.32, 104., 156.)
    step = max(1., max(tile.shape[:2])/samples)
    detail = None
    if owners is not None:
        # Resolve narrow cuts between materials as well as the silhouette.
        # The extra vertices take part in the profile fit and skin binding.
        from scipy.ndimage import maximum_filter, minimum_filter
        size = max(3, 2*int(.5*step)+1)
        detail = maximum_filter(owners, size) != minimum_filter(owners, size)
        if part['id'] == 'head' and features:
            lx, ly, rx, ry, mx, my, ex, ey, lip = features
            iy,ix = np.ogrid[:len(tile),:tile.shape[1]]
            for cx,cy in ((lx,ly),(rx,ry)):
                detail |= ((ix-cx)/ex)**2+((iy-cy)/ey)**2 < 1.45
            detail |= ((ix-mx)/(lip+ex*.35))**2+((iy-my)/ey)**2 < 1.
        if part['id'].endswith(('Leg','Arm')):
            rows = y+(np.arange(len(tile))+.5)*h/len(tile)
            for joint in part['bones'][1:]:
                detail |= (abs(rows-rest[joint][1])<h*.055)[:,None]
    region = build_layer_volume(tile, part['centerDepth'], part['thickness'],
                                sample_step=step,
                                depth_profile=part.get('depthProfile'), back_rgba=tile, detail=detail)
    # Each registered cell denotes one connected part. Thin ink bridges
    # can vanish on the mesh grid and leave floating triangles in a turn.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    triangles = region['triangles']
    edges = coo_matrix((np.ones(triangles.size, dtype=bool),
                       (triangles.ravel(), triangles[:, [1, 2, 0]].ravel())))
    count, components = connected_components(edges, directed=False)
    if count > 1:
        main = components == np.bincount(components).argmax()
        keep = main[triangles[:, 0]]
        region['triangles'] = (np.cumsum(main)-1)[triangles[keep]]
        region['face_material'] = region['face_material'][keep]
        for key in ('positions', 'uv'):
            region[key] = region[key][main]
    pos = region['positions']
    pos[:, 0] = x + w * (pos[:, 0]+.5) / tile.shape[1]
    pos[:, 1] = y + h * (pos[:, 1]+.5) / tile.shape[0]
    if 'wristShift' in part:
        # Shear the sleeve from its shoulder socket to the existing wrist.
        shoulder = rest[part['bones'][0]][1]
        pos[:, 0] += part['wristShift'] * np.clip((pos[:, 1]-shoulder)/(y+h-shoulder), 0., 1.)
    pos[:, 2] *= height / tile.shape[0]
    factor = None
    if part['id'] in ('head', 'hair'):
        # A thin tuft should have the depth of a strand. Using the radius
        # of the entire skull extrudes stray hairs into ribbons in profile.
        # Estimate local thickness with a series of inscribed discs.
        from scipy.ndimage import gaussian_filter, map_coordinates
        solid = tile[:, :, 3] >= 96
        inside = distance_transform_edt(np.pad(solid, 1))[1:-1, 1:-1]
        radius = inside.max()
        fullness = np.zeros_like(inside)
        for ratio in (.04, .09, .18, .30, .45):
            reach = ratio*radius
            gap = distance_transform_edt(inside < reach) - reach
            fullness = np.maximum(fullness, ratio*np.clip(1.-gap/max(1., .32*reach), 0., 1.))
        fullness = gaussian_filter(fullness, max(.8, radius*.026))
        u, v = region['uv'].T
        local = map_coordinates(fullness, (v*len(tile)-.5, u*tile.shape[1]-.5), order=1, mode='nearest')
        centre = part['centerDepth']
        if 'depthProfile' in part:
            row, offset, _ = np.array(part['depthProfile']).T
            centre += np.interp(v, row, offset)
        factor = np.clip(np.sqrt(local/.40), .14, 1.)
        pos[:, 2] = centre*height + (pos[:, 2]-centre*height)*factor
    if 'nape' in part:
        # Align the junction with the neck while preserving the painted
        # endpoints and the clearance behind the shoulders.
        source, target = part['nape']
        v = region['uv'][:, 1]
        pos[:, 1] = y + h*np.interp(v, [0, source, 1], [0, target, 1])
    if part['id'] == 'body':
        # Sweep inscribed spheres instead of extruding a whole scanline.
        # The distance to the nearest valid centre gives the largest depth
        # at each radius. Separate ears and tufts cannot inflate one another.
        import cv2
        from scipy.ndimage import gaussian_filter, map_coordinates
        solid = np.pad(tile[:, :, 3] >= 96, 1).astype(np.uint8)
        inside = cv2.distanceTransform(solid, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
        envelope = np.zeros_like(inside)
        for radius in np.linspace(1., inside.max(), max(2, int(np.ceil(inside.max()/step)))):
            gap = cv2.distanceTransform((inside < radius).astype(np.uint8), cv2.DIST_L2,
                                        cv2.DIST_MASK_PRECISE)
            np.maximum(envelope, (radius-.5)**2 - gap*gap, out=envelope)
        uv = region['uv']*tile.shape[1::-1]-.5
        depth = map_coordinates(gaussian_filter(np.sqrt(envelope), step*.65),
                                uv[:, ::-1].T, order=1, mode='nearest')
        pos[:, 2] = np.sign(pos[:, 2])*depth*part['thickness']*height/tile.shape[1]
    lateral = None
    if 'skull' in part:
        from .sheet_head import shape_head
        shape_head(region, part, height, side_atlas, features, factor)
    elif side_atlas is not None or part.get('fitSections'):
        from .sheet_sections import fit_section
        lateral = fit_section(region, part, height, side_atlas)
    if part['id'] == 'outfit':
        # A tail or side decoration can project beyond the garment. Treat the
        # unpaired extension as a rear attachment, keeping the shoulders clear.
        from scipy.ndimage import gaussian_filter1d
        occupied = tile[:, :, 3] >= 96
        center = (500.-x) * tile.shape[1]/w
        l = np.argmax(occupied, axis=1)
        r = tile.shape[1]-1-np.argmax(occupied[:, ::-1], axis=1)
        core = gaussian_filter1d(np.maximum(1., np.minimum(center-l,r-center)), 2.)
        pixel_x, pixel_y = (region['uv'] * tile.shape[1::-1] - .5).T
        radius = np.interp(pixel_y, np.arange(len(core)), core)
        overhang = abs(pixel_x-center) - radius
        extension = np.clip((overhang-3.) / (.09*tile.shape[1]), 0, 1)
        pos[:,2] -= extension * (pos[:,2]*.68 + part['thickness']*height*.61)
        if rest is not None and part.get('sleeveClearance'):
            seat_collar(pos, rest, height)
            # A cape may flare at the elbow and taper before the cuff.
            # Roll both cloth surfaces behind the resting forearm, keeping
            # the painted outline, panel thickness and all joints in place.
            for side, sign in (('left', 1), ('right', -1)):
                shoulder = rest[side+'UpperArm']
                reach = np.linalg.norm(rest[side+'Hand'] - shoulder)
                along = (pos[:, 1]-shoulder[1])/reach
                # Match the hanging directions in restArm. Allow for inward sway.
                edge = abs(shoulder[0]-500.) + reach*(.275*along-.04)
                contact = np.clip((radius*w/tile.shape[1]-edge)/(.035*reach), 0, 1)
                across = sign*(pos[:, 0]-500.) - edge
                roll = np.clip((across/reach+.13)/.17, 0, 1)
                band = np.clip((along-.25)/.25, 0, 1)*np.clip((1.19-along)/.25, 0, 1)
                pos[:, 2] -= .11*reach*contact*band*roll*(1-extension)
    if relief is not None:
        from scipy.ndimage import map_coordinates
        uv = region['uv']*tile.shape[1::-1]-.5
        height_field = map_coordinates(relief,uv[:,::-1].T,order=1,mode='nearest')
        weight = np.clip((pos[:,2]/height-part['centerDepth'])/part['thickness']*3.,-1.,1.)
        if outer is not None:
            # The face and lining relief belongs only to the inside.
            weight = np.maximum(0., weight)
        pos[:,2] += weight*height_field*min(.006*height,.018*w)
    region['normals'] = _normals(pos, region['triangles'])
    region['fit_to_front'] = False
    if 'rearCrop' in part:
        x0, y0, x1, y1 = part['rearCrop']
        rear = atlas[y0:y1, x0:x1]
        # A back view faces the other way. Register each opaque row to the same
        # section on the solid, using the illustrated rear instead of a second face.
        def edges(texture, fraction):
            mask = texture[:, :, 3] >= 96
            rows = np.flatnonzero(mask.any(axis=1))
            y = np.clip(fraction * len(mask) - .5, 0, len(mask)-1)
            left = np.argmax(mask[rows], axis=1)
            right = mask.shape[1]-1-np.argmax(mask[rows, ::-1], axis=1)
            return np.interp(y, rows, left), np.interp(y, rows, right), y

        if part['id'] == 'body':
            # Bake the rear on the same contour as the front. Interpolating
            # rear UVs across two different tufts can run through background
            # or turn a few outline pixels into a stripe along the seam.
            front, dist = _rim_paint(tile)
            back, _ = _rim_paint(rear)
            h, w = tile.shape[:2]
            v = (np.arange(h)+.5)/h
            a, b, _ = edges(tile, v)
            left, right, row = edges(rear, v)
            t = (np.arange(w)-a[:, None])/np.maximum(1., b-a)[:, None]
            col = right[:, None]-np.clip(t, 0, 1)*(right-left)[:, None]
            back = cv2.remap(back, col.astype(np.float32),
                             np.broadcast_to(row[:, None], (h, w)).astype(np.float32),
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            # Both halves meet on the shared ring. Keep the original front
            # painting and transition to the rear within one mesh interval.
            blend = np.clip((dist-1.)/step, 0., 1.)[:, :, None]
            region['front_rgba'] = front
            region['back_rgba'] = np.rint(front*(1.-blend)+back*blend).astype(np.uint8)
            return region

        if 'skull' in part and 'crown' not in part:
            from .sheet_head import fit_cap
            fit_cap(region, part, height, rear)
            # The actual silhouette, including gaps between locks, is
            # already in the mesh. Avoid extruding the ink at its rim.
            region['front_rgba'], _ = _rim_paint(tile)
            region['back_rgba'], _ = _rim_paint(rear)
            return region

        u, v = region['uv'].T
        a, b, _ = edges(tile, v)
        across = np.clip((u*tile.shape[1]-.5-a) / np.maximum(1., b-a), 0, 1)
        left, right, row = edges(rear, v)
        col = right-across*(right-left)
        region['back_uv'] = (np.column_stack((col, row))+.5)/np.array(rear.shape[1::-1])
        region['back_rgba'] = rear
        if part['id'] in ('head', 'outfit'):
            _wrap_rear(region, part, height, across, left, right, row)
        if part['id'] == 'outfit':
            # A projecting detail (e.g. a tail) can be absent from the
            # rear illustration. Retain its own paint around both sides.
            attachment = extension[region['triangles']].mean(axis=1) > .2
            region['face_material'][attachment] = 0
    if part['id'] == 'hair' and outer is not None:
        # Classify the crown in its rest shape. Once the garment pushes
        # both surfaces behind the head, depth no longer identifies the lining.
        crown = part['crown']
        faces = region['triangles']
        y, z = pos[faces, 1], pos[faces, 2]
        cap = y.max(axis=1) < crown['top'] + .97*crown['height']
        region['face_material'][cap & (z.mean(axis=1) < crown['center'][1])] = 1
    if defer_wrap:
        return region
    return wrap_cutout(region, atlas, part, height, outer, lateral=lateral, factor=factor)


def wrap_cutout(region, atlas, part, height, outer, *, lateral=None, factor=None):
    """Register paint on the finished volume before skin binding."""
    from scipy.ndimage import distance_transform_edt

    pos = region['positions']
    tile = region['front_rgba']
    if 'crown' in part:
        _crown_uv(region, atlas, part)
        if outer is not None:
            # The lining faces the wearer. Register the other side by
            # fractional width at each row, using one chart for both
            # the covered skull and the part hanging from the nape.
            crown = part['crown']
            px, py, pz = pos.T
            cx, cz = crown['center']
            longitude = np.arctan2(px-cx, cz-pz)
            around = np.clip(.5-.25*longitude, .02, .98)
            v = np.clip((py-crown['top'])/crown['fullHeight'], 0., 1.)
            # The outer material continues across the covered crown.
            upper = ((py-crown['top'] < .06*crown['height'])
                     & (pz-cz < .11*crown['height']))
            region['face_material'][upper[region['triangles']].all(axis=1)] = 1
            if part['id'] == 'hair':
                mask = tile[:, :, 3] >= 128
                row = region['uv'][:, 1]*len(mask)-.5
                left = np.interp(row, np.arange(len(mask)), mask.argmax(axis=1))
                right = np.interp(row, np.arange(len(mask)), mask.shape[1]-1-mask[:, ::-1].argmax(axis=1))
                across = (right-region['uv'][:, 0]*mask.shape[1]+.5)/np.maximum(1., right-left)
                blend = np.clip(((py-crown['top'])/crown['height']-.65)/.35, 0., 1.)
                around += blend*(np.clip(across, .02, .98)-around)
                region['face_material'][region['face_material'] == 2] = 1
            region['back_uv'] = np.column_stack((around, v))
            region['back_rgba'] = outer
    elif lateral is None and part['id'].endswith(('Arm', 'Leg')):
        paint, _ = _rim_paint(tile)
        region['front_rgba'] = region['back_rgba'] = paint
        _shade_rim(region, tile, part, height)
        return region
    elif lateral is None and part['id'] == 'hair':
        _shade_rim(region, tile, part, height)
    if part['id'] == 'head' and outer is None:
        # Above the crown, the rear painting can depict a different
        # ornament. Keep thin projecting details on their own paint.
        fringe = (factor < .68) & (region['uv'][:, 1] < .35)
        region['face_material'][fringe[region['triangles']].all(axis=1)] = 0
    if lateral is not None:
        region['face_material'][lateral.pop('lateral')] = 2
        region.update(lateral)
    # Give rim vertices a UV inside their own opaque island. This also avoids
    # sampling through gaps between fingers or through holes in curls.
    charts = ('front', 'back', 'side') if 'crown' in part and part['id'] == 'hair' else ('front', 'back')
    for face in charts:
        texture = region[face+'_rgba']
        size = np.array(texture.shape[1::-1])
        uv = region.get(face+'_uv', region['uv']).copy()
        ix, iy = np.clip((uv*size).astype(int), 0, size-1).T
        void = texture[:, :, 3] < 160
        affected = void[iy, ix]
        if affected.any():
            near = distance_transform_edt(void, return_distances=False, return_indices=True)
            uv[affected] = (near[:, iy[affected], ix[affected]][::-1].T+.5)/size
        # At a grazing angle a one-pixel ink outline can cover an entire
        # sleeve. Sample just inside the contour on side-facing vertices.
        # Keep thin wisps and fingers whose nearest solid patch is far away.
        margin = np.clip(min(size)*.026, 2., 7.)
        depth = distance_transform_edt(np.pad(~void, 1))[1:-1, 1:-1]
        if depth.max() > margin:
            distance, nearest = distance_transform_edt(depth <= margin, return_indices=True)
            ix, iy = np.clip((uv*size).astype(int), 0, size-1).T
            grazing = np.abs(region['normals'][:, 0]) > .5
            if part['id'] == 'head' and face == 'front':
                # The outline below the jaw is only a few pixels tall
                # in front but spans the whole underside in profile.
                grazing |= region['normals'][:, 1] > .5
            inset = grazing & (depth[iy, ix] <= margin) & (distance[iy, ix] < margin*1.55)
            uv[inset] = (nearest[:, iy[inset], ix[inset]][::-1].T+.5)/size
        region[face+'_uv'] = uv
    return region
