"""Assign visible features to their own skinned surfaces before tessellation."""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, distance_transform_edt


def _seam(tile, start, stop):
    """Prefer a painted seam crossing the part over a small motif or a single crease."""
    rgb = tile[:, :, :3].astype(float)
    solid = tile[:, :, 3] >= 128
    both = solid[1:] & solid[:-1]
    contrast = np.linalg.norm(np.diff(rgb,axis=0),axis=2)
    score = (contrast.clip(max=100)*both).sum(axis=1)/np.maximum(1,both.sum(axis=1))
    score = gaussian_filter1d(score,max(.7,len(tile)*.006))
    rows = np.arange(round(len(tile)*start),round(len(tile)*stop))
    return int(rows[np.argmax(score[rows])]+1)


def describe(parts, atlases, landmarks, lids, height):
    """Keep edit boundaries independent of the viewing angle and animation."""
    layers = {}
    humanoid = any(part['id']=='head' for part in parts)
    for part in parts:
        if part.get('surface') != 'cutout':
            continue
        name = part['id']
        x0,y0,x1,y1 = part['crop']
        tile = atlases[name][y0:y1,x0:x1]
        h,w = tile.shape[:2]
        px,py,width,depth = part['placement']
        j,i = np.indices((h,w))
        solid = tile[:,:,3]>=96
        owner = np.zeros((h,w), dtype=np.uint8)
        names = [name]
        cap = 'skull' in part and 'rearCrop' in part and 'crown' not in part
        def assign(key, mask):
            owner[mask] = len(names)
            names.append(name+'.'+key)

        if name in ('head','body') and landmarks:
            lx,ly,rx,ry,mx,my,ex,ey,lip = landmarks
            if name=='head':
                # Preserve the coloured fringe as it descends in front of
                # the skin. Sample both cheeks, where skin is usually visible.
                cheek = ((abs(i-mx)<ex*.9) & (j>max(ly,ry)+ey*.42) & (j<my)) & solid
                if cheek.any():
                    colour = np.median(tile[cheek,:3],axis=0)
                    contrast = np.linalg.norm(tile[:,:,:3]-colour,axis=2)
                    fringe = gaussian_filter((contrast>64).astype(float),max(1.,ex*.083))>.56
                    face = ((i-mx)/(2.72*ex))**2+((j-ly)/(3.28*ey))**2
                    hair = (face>1.) | ((j<ly+.4*ey) & fringe)
                    assign('fringe', hair & (j>ly-2.42*ey))
                    assign('crown', hair & (j<=ly-2.42*ey))
                    for side,sign in [('right',-1),('left',1)]:
                        assign(side+'Lock', hair & (sign*(i-mx)>2.36*ex) & (j>ly-2.4*ey))
            for side,x,y in [('right',lx,ly),('left',rx,ry)]:
                u,v = (i-x)/ex,(j-y)/ey
                assign(side+'Cheek', (u*u+((v-1.35)*1.65)**2<1.) & (owner==0))
                assign(side+'Brow', (u*u+((v+1.7)*1.66)**2<1.) & (owner==0))
                aperture = (lids[:,:w,3]>18)&(abs(u)<1.52)
                assign(side+'Eye', aperture | (u*u+v*v<.84))
            if name == 'head':
                assign('nose', ((i-mx)/(.54*ex))**2+((j-(ly+ry+2*my)/4)/(.52*ey))**2<1.)
            assign('lips', ((i-mx)/(lip+ex*.62))**2+((j-my)/(.81*ex))**2<1.)
        elif name=='hair' and 'crown' in part:
            crown = part['crown']
            root = np.clip((crown['top']+crown['height']*.72-py)/depth,.12,.89)
            below = j>=root*h
            # Each distinct lock crossing the nape owns its continuation
            # down to its tip, even on an asymmetric style.
            from scipy.ndimage import label
            locks,_ = label(below & solid, structure=np.ones((3,3)))
            major = np.flatnonzero(np.bincount(locks.ravel())[1:]>.012*solid.sum())+1
            if len(major)>1:
                for n,k in enumerate(major):
                    assign(f'lock{n+1}', locks==k)
            else:
                horizontal = (px+(i+.5)*width/w-height*.5)/width
                assign('back', below)
                assign('rightLock', below & (horizontal<-.18))
                assign('leftLock', below & (horizontal>.18))
        elif name=='outfit':
            collar = _seam(tile,.06,.22)
            waist = _seam(tile,.31,.61)
            hem = _seam(tile,.82,.97)
            assign('collar', j<collar)
            assign('lower', j>=waist)
            assign('hem', j>=hem)
            centre = (height*.5-px)*w/width
            left = np.argmax(solid,axis=1)
            right = w-1-np.argmax(solid[:,::-1],axis=1)
            radius = gaussian_filter1d(np.minimum(centre-left,right-centre),max(1.,h*.022))
            assign('extension', abs(i-centre)>radius[:,None]+w*.075)
        elif name.endswith('Arm') and humanoid:
            assign('cuff',j>=_seam(tile,.63,.94))
        elif name.endswith('Leg') and humanoid:
            assign('shoe',j>=_seam(tile,.69,.91))
        elif not cap:
            continue
        if cap:
            names.append('head.hairCap')
        # Shallow relief follows light and dark paint at the scale of
        # a fabric fold or lock. Let it die out at the silhouette.
        relief = None
        if name in ('hair','head'):
            value = tile[:,:,:3].mean(axis=2)
            scale = max(1.,min(h,w)*.017)
            relief = gaussian_filter(value,scale)-gaussian_filter(value,4*scale)
            relief = np.tanh(relief/35.) * np.minimum(1.,distance_transform_edt(solid)/(3*scale))
            if name=='head':
                mask = np.isin(owner, [k for k,item in enumerate(names) if item.endswith(('Lock','crown','fringe'))])
                relief *= gaussian_filter(mask.astype(float),scale)
        layers[name] = (names,owner,relief)
    return layers


def surface_groups(region, spec, name, landmarks, scale):
    """Return disjoint triangles with independent indices and matching boundary vertices."""
    faces = region['triangles']
    if 'digits' in region:
        from .image_hand import FINGERS
        u,v = region['digits'][faces,:2].mean(axis=1).T
        finger = np.argmin(abs(u[:,None]-np.array([f[1] for f in FINGERS])),axis=1)+1
        finger[v<.51] = 0
        finger[(u>.44)&(v<.72)] = 5
        names = [name]+[name+'.'+f[0] for f in FINGERS]+[name+'.Thumb']
        for k in np.unique(finger):
            yield names[k], np.flatnonzero(finger==k), None
        return
    if spec is None:
        # Lining is a structural part of the garment, even without painted
        # detail groups. Its material also identifies the panel for draping.
        indices = np.arange(len(faces))
        if 'hem_return' in region:
            lining = region['hem_return']
            yield name, indices[:lining.start], None
            yield name+'.lining', indices[lining], None
        else:
            yield name, indices, None
        return
    names,owner,_ = spec
    size = np.array(owner.shape[::-1])
    uv = region['uv']*size
    x,y = np.clip(uv[faces].mean(axis=1).astype(int),0,size-1).T
    feature = owner[y,x]
    if name == 'outfit':
        feature[region['face_material']==2] = names.index('outfit.extension')
        if 'hem_return' in region:
            feature[region['hem_return']] = len(names)
            feature[region['facing']] = len(names)+1
            names = [*names,'outfit.lining','outfit.facing']
    if name in ('head','body'):
        feature[region['face_material']!=0] = 0
        if 'head.hairCap' in names:
            feature[region['face_material']==1] = names.index('head.hairCap')
    targets = {}
    if name == 'head' and landmarks:
        from .sheet_expression import expression_offsets
        targets = expression_offsets(region,uv,landmarks,scale)
    for k in np.unique(feature):
        indices = np.flatnonzero(feature==k)
        key = names[k]
        morph = None
        if targets:
            # Compute each offset once in the intact volume. All copies of
            # a material boundary receive the same delta, including the jaw.
            vertices = np.unique(faces[indices])
            morph = {label:delta for label,delta in targets.items() if delta[vertices].any()}
        elif key.endswith('Eye'):
            right = key.endswith('rightEye')
            x,y = landmarks[:2] if right else landmarks[2:4]
            w,h = landmarks[6:8]
            u,v = ((uv-(x,y))/(w,h)).T
            # Slide the lids round the globe. Coincident borders are
            # immobile, including a boundary cut by an overhanging bang.
            falloff = np.maximum(0.,1.-u*u-v*v*.78)**1.5
            falloff[faces[feature!=k].ravel()] = 0.
            offset = np.zeros_like(region['positions'])
            offset[:,1] = -.19*v*h*scale[1]*falloff
            offset[:,2] = .072*w*scale[0]*falloff
            morph = {'lidRight' if right else 'lidLeft':offset}
        yield key, indices, morph
