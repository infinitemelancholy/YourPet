import { BufferAttribute, DynamicDrawUsage, MathUtils, Mesh, Quaternion, Vector3 } from 'three'
import { hemCage } from './hem'
import type { VRM } from '@pixiv/three-vrm'

// Inertial follow in the pelvis frame. The input displacement is the change
// of the attachment since the last sample, not an authored animation phase.
class Follow {
  lag = 0
  velocity = 0
  advance(change: number, dt: number, frequency: number, limit: number) {
    const steps = Math.ceil(dt * 120)
    const h = dt / steps
    for (let i = 0; i < steps; i++) {
      this.lag -= change / steps
      this.velocity -= h * frequency * (frequency * this.lag + 1.08 * this.velocity)
      this.lag = MathUtils.clamp(this.lag + this.velocity*h, -limit, limit)
    }
    return this.lag
  }
  clear() { this.lag = this.velocity = 0 }
}

export function bindDrape(vrm: VRM) {
  // The generated shell, facing and lining share bind-space boundaries.
  // Displace coincident points identically before ordinary skinning, never
  // deform imported models that don't use this garment layout.
  const buffers = new Map<BufferAttribute, {normal:BufferAttribute, skinWeight:BufferAttribute}>()
  let lined = false
  vrm.scene.traverse(obj => {
    if (!(obj instanceof Mesh)) return
    const materials = [obj.material].flat()
    if (materials.some(m => m.name === 'outfit lining')) lined = true
    if (!materials.some(m => m.name.startsWith('outfit '))) return
    const {position, normal, skinWeight} = obj.geometry.attributes
    buffers.set(position,{normal,skinWeight})
  })
  if (!lined) return

  let top = -Infinity, bottom = Infinity
  for (const [p] of buffers) for (let i = 0; i < p.count; i++) {
    const y = p.getY(i)
    top = Math.max(y,top)
    bottom = Math.min(y,bottom)
  }
  // Find the fitted section above the flare. A close-fitting short jacket
  // and a wide, long skirt should not respond with the same amplitude.
  let halfDepth = 0
  const bands = new Float32Array(32)
  const level = (y: number) => (top-y)/(top-bottom)
  for (const [p] of buffers) for (let i = 0; i < p.count; i++) {
    const row = Math.round(31*level(p.getY(i)))
    if (row>=24) halfDepth = Math.max(halfDepth, Math.abs(p.getZ(i)))
    bands[row] = Math.max(bands[row],Math.abs(p.getX(i)))
  }
  let waist = 9
  for (let i = 10; i <= 19; i++) if (bands[i] < bands[waist]) waist = i
  const radius = Math.max(...bands.slice(24))
  const drop = (top-bottom)*(1-waist/31)
  const loose = MathUtils.smoothstep(radius / bands[waist],1.02,1.83)
  const frequency = MathUtils.clamp(8.2/Math.sqrt(drop),12,26)
  const range = Math.min(.26*drop,.34*radius)*(.27+.73*loose)
  const cage = hemCage(radius,halfDepth,bands[waist],drop)
  const sections: {
    p: BufferAttribute, n: BufferAttribute, positions: ArrayLike<number>, normals: ArrayLike<number>,
    moving: number[], falloff: Float32Array, angle: Float32Array, weights: BufferAttribute
  }[] = []
  for (const [p,{normal:n,skinWeight:weights}] of buffers) {
    const moving: number[] = []
    const angle = new Float32Array(p.count)
    const falloff = new Float32Array(p.count)
    for (let i = 0; i < p.count; i++) {
      const t = (31*level(p.getY(i))-waist)/(31-waist)
      if (t <= 0) continue
      moving.push(i)
      angle[i] = cage.coordinate(p.getX(i),p.getZ(i))
      falloff[i] = t*t*(1.6-.6*t)
    }
    if (!moving.length) continue
    p.setUsage(DynamicDrawUsage)
    n.setUsage(DynamicDrawUsage)
    sections.push({ p, n, positions:p.array.slice(), normals:n.array.slice(), moving, falloff, angle, weights })
  }
  const hips = vrm.humanoid.getRawBoneNode('hips')!
  const anchorHeight = hips.getWorldPosition(new Vector3()).y
  const legs = (['left','right'] as const).map(s => ({
    hip:vrm.humanoid.getRawBoneNode(`${s}UpperLeg`)!,
    knee:vrm.humanoid.getRawBoneNode(`${s}LowerLeg`)!,
    foot:vrm.humanoid.getRawBoneNode(`${s}Foot`)!,
    ankle:new Vector3(), outward:new Vector3(),
    direction:new Vector3(), start:new Vector3(), axis:new Vector3(), radius:0,
    normal:new Vector3(), inverse:new Quaternion(), length:0
  }))
  const old = new Vector3(), anchor = new Vector3(), delta = new Vector3()
  const inv = new Quaternion(), forward = new Vector3(), tmp = new Vector3()
  const side = new Follow(), depth = new Follow(), turn = new Follow()
  const cloth = new Vector3(), posed = new Vector3(), shift = new Vector3()
  const gradient = new Vector3(), origin = new Vector3()
  let previousYaw = 0, ready = false

  function update(dt: number) {
    hips.getWorldPosition(anchor)
    hips.getWorldQuaternion(inv)
    forward.set(0,0,1).applyQuaternion(inv)
    const yaw = Math.atan2(forward.x, forward.z)
    inv.invert()
    // A cut or a seek has no physically meaningful velocity. A zero step
    // from a camera change must preserve a still frame exactly.
    if (ready && dt === 0) return
    if (!ready || dt > .16) {
      side.clear(); depth.clear(); turn.clear()
      ready = true
    } else {
      delta.subVectors(anchor,old).applyQuaternion(inv)
      const angle = yaw-previousYaw
      side.advance(delta.x,dt,frequency,range)
      depth.advance(delta.z,dt,frequency,range)
      turn.advance(Math.atan2(Math.sin(angle),Math.cos(angle)),dt,frequency,.44)
    }
    previousYaw = yaw
    old.copy(anchor)
    for (const leg of legs) {
      leg.start.copy(leg.hip.getWorldPosition(tmp)).sub(anchor).applyQuaternion(inv)
      leg.axis.copy(leg.knee.getWorldPosition(tmp)).sub(anchor).applyQuaternion(inv).sub(leg.start)
      leg.direction.copy(leg.axis).normalize()
      leg.length = leg.axis.length()
      leg.radius = Math.min(radius*.40,leg.length*.22)
      leg.start.y += anchorHeight-bottom-drop
      leg.normal.set(0,leg.direction.z,-leg.direction.y).normalize()
      leg.inverse.copy(leg.hip.quaternion).invert()
      leg.ankle.copy(leg.foot.getWorldPosition(tmp)).sub(anchor).applyQuaternion(inv)
      leg.outward.set(leg.ankle.x,0,leg.ankle.z).normalize()
    }
    const twist = turn.lag * (.38+.62*loose)
    cage.solve(dt,side.lag,depth.lag,twist,legs)
    const lifting = legs.filter(leg=>leg.direction.z>.08)
    const folded = legs.filter(leg=>leg.ankle.z<0 && leg.ankle.y>bottom-anchorHeight-2*leg.radius)
    for (const {p,n,positions:pos,normals,moving,falloff,angle,weights} of sections) {
      for (const i of moving) {
        const j = i*3, x = pos[j], z = pos[j+2], f = falloff[i]
        const a = twist*f, c = Math.cos(a), s = Math.sin(a)
        cage.sample(angle[i],tmp)
        cloth.set(x+tmp.x*f,pos[j+1]+tmp.y*f,z+tmp.z*f)
        if (lifting.length && z>-.5*legs[0].radius) {
          // The generated front panel shares the pelvis and two upper legs.
          // Test the posed point, then project the contact normal back through
          // the same linear blend so the GPU applies the correction only once.
          posed.copy(cloth)
          for (let index=0; index<legs.length; index++) {
            const leg=legs[index]
            origin.set(leg.start.x,anchorHeight,leg.start.z)
            shift.subVectors(cloth,origin).applyQuaternion(leg.hip.quaternion).add(origin).sub(cloth)
            posed.addScaledVector(shift,weights.getComponent(i,2+index))
          }
          for (const leg of lifting) {
            origin.set(leg.start.x,anchorHeight,leg.start.z)
            shift.subVectors(posed,origin)
            const t = MathUtils.clamp(shift.dot(leg.axis)/leg.axis.lengthSq(),0,1)
            const knee = leg.start.x+leg.axis.x
            // A long panel covers the full sweep from the knee to the shin.
            // Shifting the whole panel to the ankle can uncover the knee.
            const calf = MathUtils.smoothstep(anchorHeight-pos[j+1],leg.length*.8,leg.length*1.4)
            const sweep = calf*(leg.ankle.x-knee)
            const offset = shift.x-t*leg.axis.x
            const lateral = Math.abs(offset-MathUtils.clamp(offset,Math.min(0,sweep),Math.max(0,sweep)))
            const gap = leg.radius*1.38-shift.dot(leg.normal)
            if (gap<=0 || lateral>=3*leg.radius) continue
            const blend = (1-MathUtils.smoothstep(lateral,1.2*leg.radius,3*leg.radius))*
              MathUtils.smoothstep(z,-.5*leg.radius,leg.radius)*MathUtils.smoothstep(leg.direction.z,.08,.32)*
              MathUtils.smoothstep(anchorHeight-pos[j+1],-1.5*leg.radius,-.2*leg.radius)
            gradient.copy(leg.normal)
            for (let index=0; index<legs.length; index++) {
              const source=legs[index]
              shift.copy(leg.normal).applyQuaternion(source.inverse).sub(leg.normal)
              gradient.addScaledVector(shift,weights.getComponent(i,2+index))
            }
            cloth.addScaledVector(gradient,blend*gap/gradient.lengthSq())
            posed.addScaledVector(leg.normal,blend*gap)
          }
        }
        // A flexed knee can carry the heel through the back panel.
        for (const {ankle,outward,radius:r} of folded) {
          const y = cloth.y-anchorHeight-ankle.y
          const lateral = Math.abs(outward.z*x-outward.x*z)
          const gap = ankle.dot(outward)+1.75*r-cloth.dot(outward)
          if (gap<=0 || lateral>3.5*r || cloth.dot(outward)<=0) continue
          const blend = MathUtils.smoothstep(-ankle.z,0,r)*
            MathUtils.smoothstep(ankle.y+anchorHeight-bottom,-2*r,0)*
            (1-MathUtils.smoothstep(lateral,1.65*r,3.5*r))*
            (1-MathUtils.smoothstep(y,1.1*r,3*r))*
            MathUtils.smoothstep(anchorHeight-pos[j+1],0,r)
          cloth.addScaledVector(outward,gap*blend)
        }
        p.setXYZ(i, cloth.x,cloth.y,cloth.z)
        const u = normals[j], v = normals[j+2]
        n.setXYZ(i,c*u+s*v,normals[j+1],c*v-s*u)
      }
      p.needsUpdate = n.needsUpdate = true
    }
  }
  return { update, reset() { ready = false } }
}
