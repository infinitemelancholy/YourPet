"""Separate the painted eye from skin, fringe and eyewear in head UV space."""
import numpy as np
from scipy.ndimage import binary_dilation, binary_fill_holes, gaussian_filter, gaussian_filter1d, label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, dijkstra, maximum_flow


def _socket(rgb, x, y, skin):
    """Seed a cut at the iris. Edges through similar pigments cost more than ink boundaries."""
    d = np.linalg.norm(rgb-skin, axis=2)
    dark = np.mean(rgb, axis=2) < .58*np.mean(skin)
    wing = (x > .55) & (x < 1.42) & (abs(y+.09+.15*x) < .54) & dark
    radius = np.hypot(x, y+.04)
    white = (rgb.min(axis=2)>202.) & (rgb.max(axis=2)-rgb.min(axis=2)<20.)
    prior = np.clip((.98-radius)*3., -1., 1.) + np.clip((d-47.)/70., -.56, .48)
    prior[wing] += 1.12
    prior[white & (radius<1.29)] += .92
    n = rgb.shape[0]*rgb.shape[1]
    grid = np.arange(n).reshape(x.shape)
    a = np.r_[grid[:-1].ravel(), grid[:, :-1].ravel()]
    b = np.r_[grid[1:].ravel(), grid[:, 1:].ravel()]
    diff = rgb.reshape(-1, 3)[a] - rgb.reshape(-1, 3)[b]
    # Fringe and frames can run right through the outer socket. Trace
    # colour-continuous paths back to open space outside the eye.
    distance = np.linalg.norm(diff, axis=1)
    links = coo_matrix((np.minimum(distance,80.)+1.5, (a,b)),shape=(n,n)).tocsr()
    outer = (radius>1.52) | (y< -1.31) | (x< -1.23)
    inner = (radius<.49) | ((radius<.73) & dark & (y>-.45))
    outside = dijkstra(links, directed=False, indices=grid[outer], min_only=True).reshape(x.shape)
    inside = dijkstra(links, directed=False, indices=grid[inner], min_only=True).reshape(x.shape)
    prior += np.clip((outside-inside)/82.,-1.2,1.2)
    foreground = (outside < 153.) & (inside > 1.3*outside+37.) & (d > 52.) & ~white
    foreground &= (y<-.48) | (x<-.6) | (x>.78)
    foreground &= ~wing | (inside>245.) | (x>1.14)
    prior[foreground] = -100.
    prior[white & (radius<1.19) & (y>-.33)] = 15.
    prior[wing & (x<1.16) & (y>-.6) & ~foreground] = 5.
    prior[inner] = 100.
    prior[outer] = -100.
    cost = 1. + 66.*np.exp(-np.sum(diff**2, axis=1)/3200.)
    source, sink = n, n+1
    i = np.arange(n)
    score = prior.ravel()*12.
    graph = coo_matrix((np.r_[cost, cost, score.clip(0), (-score).clip(0)].astype(np.int32),
                        (np.r_[a, b, np.full(n, source), i], np.r_[b, a, i, np.full(n, sink)])),
                       shape=(n+2, n+2)).tocsr()
    flow = maximum_flow(graph, source, sink)
    residual = graph-flow.flow
    reachable = breadth_first_order(residual, source, return_predecessors=False)
    mask = np.zeros(n+2, bool)
    mask[reachable] = True
    groups, _ = label(mask[:n].reshape(x.shape), structure=np.ones((3,3)))
    eye = groups == groups.ravel()[radius.argmin()]
    return binary_fill_holes(eye),foreground


def _eyewear(patch, skin, dist, x, y):
    """A lens rim connects both temples underneath the eye, unlike a lash."""
    ink = (dist>65.) & (patch.mean(axis=2)<.91*skin.mean())
    outside = (abs(x)>.86) | (y>.89) | (y< -1.04)
    group, _ = label(ink & outside & (abs(x)<1.6) & (abs(y)<1.6), structure=np.ones((3,3)))
    rim = set(np.unique(group[(x<-.96)&(abs(y)<.62)])) - {0}
    rim.intersection_update(np.unique(group[(x>.96)&(abs(y)<.62)]))
    rim.intersection_update(np.unique(group[(abs(x)<.42)&(y>1.17)]))
    return np.isin(group, list(rim)) if rim else None


def _crease(patch, skin, x, y, eye, h):
    """Find the thin, skin-bounded fold above the painted upper lashes."""
    # The fold is separated from the lash by a strip of light skin. A
    # connected-component cut on the iris alone will leave it behind.
    from scipy.ndimage import minimum_filter1d
    contrast = np.linalg.norm(patch-skin,axis=2)
    # The gap can be just one pixel. Looking a fixed distance down
    # samples the dark lash and misses the bottom half of the crease.
    width = 2*max(1,round(.105*h))+1
    light = minimum_filter1d(contrast,width,axis=0,mode='nearest')
    step = width//2+1
    above = np.roll(gaussian_filter1d(contrast,max(.6,h*.06),axis=0),width,axis=0)
    flank = np.maximum(above,np.roll(light,-step,axis=0))
    ridge = contrast-flank
    arch = y-.40*x*x
    band = (arch> -1.46) & (arch<-.68) & (abs(x)<1.02)
    near = binary_dilation(eye,iterations=max(2,round(.46*h)))
    stroke = band & near & (flank<53.) & (ridge>14.)
    reach = max(1,round(.10*h))
    joined = binary_dilation(stroke,iterations=reach)
    groups,_ = label(joined)
    support = np.bincount(groups.ravel(),weights=stroke.ravel())
    return (groups>0) & (support[groups]>.48*h) & ((flank<81.) | (contrast<53.))


def eyelids(tile, landmarks):
    """Register a skin field, visible aperture and original lash thickness for each eye.

    Keep the original open-eye texture untouched. The two halves of the data
    texture share the head's UV coordinates. The second stores the upper and
    lower edges and lash weight along each column of the eye's local axis.
    """
    lx, ly, rx, ry, _, _, w, h, _ = landmarks
    horizontal = np.array([rx-lx, ry-ly], float)
    horizontal /= np.linalg.norm(horizontal)
    vertical = np.array([-horizontal[1], horizontal[0]])
    rgb = tile[:, :, :3].astype(float)
    skin_map = np.zeros_like(tile)
    profiles = np.zeros_like(tile)
    profiles[:, :, 3] = 255
    for cx, cy, sign in [(lx, ly, -1), (rx, ry, 1)]:
        span = int(np.ceil(1.7*max(w, h)))
        x0, y0 = max(0,int(cx)-span), max(0,int(cy)-span)
        sub = np.s_[y0:int(cy)+span+1, x0:int(cx)+span+1]
        patch = rgb[sub]
        row, col = np.indices(patch.shape[:2])
        coords = np.stack([col+x0-cx, row+y0-cy], axis=-1)
        x = sign*(coords@horizontal)/w
        y = (coords@vertical)/h
        # Use the side of the nose, away from makeup, eyebrows and hair.
        bridge = (x<-.85)&(x>-1.48)&(y>.35)&(y<.92)
        skin = np.median(patch[bridge],axis=0) if bridge.any() else np.median(patch,axis=(0,1))
        eye,foreground = _socket(patch, x, y, skin)
        # A black upper lash crossing a dark fringe can be assigned to
        # the fringe by the colour cut. Trace only ink touching the eye
        # below the brow, in the sloping band over the iris.
        lash = (abs(x)<1.03) & (y> -1.24+.24*x*x) & (y<-.30)
        lash &= patch.mean(axis=2) < .45*skin.mean()
        stripes, n = label(lash, structure=np.ones((3,3)))
        touching = np.bincount(stripes[eye],minlength=n+1)
        eye |= (stripes>0) & (touching[stripes] > .09*w)
        # Borrow only nearby skin shading. Exclude the hair, lash ink and
        # lens rims that touch the socket, even where they have no clear gap.
        dist = np.linalg.norm(patch-skin, axis=2)
        crease = _crease(patch,skin,x,y,eye,h)
        support = np.exp(-(dist / 42.)**2) * ~binary_dilation(eye|crease, iterations=2)
        weight = gaussian_filter(support, .40*h)
        paint = gaussian_filter(patch*support[:, :, None], (.40*h,.40*h,0))
        shade = (paint + .005*skin)/(weight[:, :, None]+.005)
        white = (patch.min(axis=2)>204) & (patch.max(axis=2)-patch.min(axis=2)<22.)
        reach = binary_dilation(eye,iterations=max(3,round(.25*h)))
        # Lower ink can be separated from the iris by a bright reflection.
        # Follow it inside the socket without extending into the side locks.
        lower = (y>.65) & (abs(x)<.58) & (patch.mean(axis=2)<.84*skin.mean())
        extend = (white | lower) & reach & (x>-.92) & (y>-.25) & (y<1.40)
        eye |= extend & ~foreground
        edge = gaussian_filter(binary_dilation(eye,iterations=2).astype(float), max(.65,.028*h))
        edge = gaussian_filter(np.where(foreground & ~eye,0.,edge), .49)
        # Reconstruct the temple behind protruding outer lashes. Follow
        # the side lock from the cheek, keeping its ink edge continuous.
        rim = (x>.86) & (x<1.44) & (dist>81.) & ~white
        # Only extend colour along an edge that crosses the temple.
        # A separate patch of blush below the eye is not a side lock.
        high = rim & (y<-.80) & (y>-1.06)
        groups, _ = label(rim & (abs(y)<1.06), structure=np.ones((3,3)))
        low = rim & (y>.66) & (y<.95) & np.isin(groups, groups[high])
        if low.any():
            # Interpolate in the eye's frame, including tilted faces.
            # A straight vertical fill can cut off a curved frame or curl.
            v = np.rint(y*h).astype(int)
            row_id = v-v.min()
            anchors = np.full(row_id.max()+1,np.inf)
            np.minimum.at(anchors,row_id[rim],x[rim])
            lower = anchors[np.unique(row_id[low])]
            if len(lower)>=.16*h:
                below = np.median(lower)
                upper = anchors[np.unique(row_id[high])]
                above = np.clip(np.median(upper),below-.26,below+.13)
                t = np.clip((y+.91)/1.58,0.,1.)
                curve = (1.-t)*above+t*below+4*t*(1.-t)*(.06+.30*max(0.,below-above))
                across = x-curve
                band = np.clip((.92-abs(y+.06))*3.2,0.,1.)
                # The lash can project beyond the temple onto a light lock.
                # Include this tapered tip without erasing the entire lock.
                tip = (x>1.) & (x<1.51) & (abs(y)<.47) & (patch.mean(axis=2)<skin.mean()*.51)
                hide = np.clip((.38-across)*5.,0.,1.)*np.clip((x-.64)*4.,0.,1.)
                hide = np.maximum(hide, gaussian_filter(tip.astype(float),.68)*1.35).clip(0.,1.)
                edge = np.maximum(edge,band*hide)
                # Sample both sides of the contour below the eyelashes.
                # Sampling only the dark boundary leaves a solid bar.
                swatch = patch[(y>.66) & (y<.95) & (x>=below-.02) & (x<below+.47)]
                if len(swatch):
                    dark,light = np.percentile(swatch,[5,72],axis=0)
                    lock = dark + (light-dark)*np.clip(across*w*.48,0.,1.)[:,:,None]
                    alpha = np.clip(across*w*.69+.48,0.,1.)*np.clip((x-.66)*5.,0.,1.)
                    shade += (lock-shade)*alpha[:,:,None]
        edge = gaussian_filter(edge,.50)
        edge[eye] = 1.
        edge = np.maximum(edge,gaussian_filter(crease.astype(float),.7))
        frame = _eyewear(patch,skin,dist,x,y)
        if frame is not None:
            edge[frame] = 0.
            eye &= ~frame
        active = (edge>0.) & (x > -(rx-lx)*.5/w)
        layer = skin_map[sub]
        layer[active, :3] = shade[active].round()
        layer[active, 3] = np.rint(edge[active]*255)
        # Project the upper and lower limits along the tilted eye axis.
        u = np.rint(x*w).astype(int)
        col_id = u-u.min()
        length = int(col_id.max())+1
        top, bottom = np.ones(length), -np.ones(length)
        np.minimum.at(top,col_id[eye],y[eye])
        np.maximum.at(bottom,col_id[eye],y[eye])
        valid = top<bottom
        for curve in (top, bottom):
            curve[:] = gaussian_filter1d(np.interp(np.arange(length),np.flatnonzero(valid),curve[valid]),max(.7,.19*w))
        ink = eye & (y<top[col_id]+.36) & (np.mean(patch,axis=2)<.55*np.mean(skin))
        thickness = gaussian_filter1d(np.bincount(col_id[ink],minlength=length).astype(float)/h,max(.8,.05*w))
        limits = np.stack([.5+top/3, .5+bottom/3, thickness],axis=1).clip(0,1)
        own = (x>-(rx-lx)*.5/w) & (abs(y)<1.55) & (x<1.55)
        profiles[sub][own,:3] = np.rint(255*limits[col_id[own]])
    return np.concatenate([skin_map,profiles],axis=1)
