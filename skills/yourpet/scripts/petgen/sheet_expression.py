"""Local facial muscle fields on the registered head, in image-space units."""

import numpy as np


def expression_offsets(region, uv, landmarks, scale):
    lx,ly,rx,ry,mx,my,ex,ey,lip = landmarks
    # Use the eye line as the local horizontal even on a tilted drawing.
    right = np.array([rx-lx,ry-ly],dtype=float)
    right /= np.linalg.norm(right)
    down = np.array([-right[1],right[0]])
    forward = np.zeros(len(uv),dtype=bool)
    forward[region['triangles'][region['face_material']==0].ravel()] = True
    fields = {}

    def push(name, mask, dx=0., dy=0., dz=0.):
        active = mask*forward
        direction = np.outer(active*dx,right)+np.outer(active*dy,down)
        delta = np.column_stack((direction*scale, active*dz*scale[0])).astype('f4')
        if name in fields:
            fields[name] += delta
        else:
            fields[name] = delta

    def patch(x,y):
        return np.maximum(0.,1.-x*x-y*y)**2

    # Mouth and chin share the jaw motion. Slide the lower face down and
    # back, preserving the nose and the unpainted rear of the skull.
    x,y = ((uv-(mx,my)) @ np.stack((right,down)).T / ex).T
    jaw = patch(x/2.15,(y-.73)/1.58)
    push('aa',jaw,dy=.31*ex,dz=-.105*ex)
    push('jawForward',jaw,dz=.19*ex)
    lips = patch(x/1.24,y/1.03)
    push('mouthPucker',lips,dx=-.34*x*ex,dz=.19*ex)
    push('mouthFunnel',lips,dx=-.22*x*ex,dz=.11*ex)
    for side, sign, cx, cy in [('Right',-1,lx,ly),('Left',1,rx,ry)]:
        u,v = ((uv-(cx,cy)) @ np.stack((right,down)).T / (ex,ey)).T
        outer = sign*u
        socket = patch(u/1.18,v/1.24)
        push('blink'+side,socket,dy=-.32*v*ey,dz=.055*ex)
        push('eyeWide'+side,socket,dy=.22*v*ey)
        push('eyeSquint'+side,socket,dy=-.23*v*ey,dz=.054*ex)
        arch = patch(u/1.19,(v+1.73)/.84)
        push('browInnerUp',arch,dy=-.24*ey*(1.-outer))
        push('browOuterUp'+side,arch,dy=-.31*ey*(1.+outer))
        push('browDown'+side,arch,dy=.26*ey*(1.-.6*outer))
        cheek = patch(u/1.35,(v-1.34)/1.22)
        push('cheekPuff',cheek,dx=.12*sign*ex,dz=.29*ex)
        push('cheekSquint'+side,cheek,dy=-.25*ey,dz=.12*ex)
        nose = patch((x-.42*sign)/.7,(y+.73)/.74)
        push('noseSneer'+side,nose,dy=-.12*ey,dz=.06*ex)
        corner = patch((x-sign*min(.66,lip/ex))/.72,y/.75)
        push('mouthSmile'+side,corner,dx=.09*sign*ex,dy=-.12*ex)
        push('mouthFrown'+side,corner,dy=.16*ex)
        push('mouthDimple'+side,corner,dz=-.10*ex)
        lower = patch((x-.32*sign)/.67,(y-.27)/.66)
        push('mouthLowerDown'+side,lower,dy=.15*ex)
        push('jaw'+side,jaw,dx=.21*sign*ex)
    return fields
