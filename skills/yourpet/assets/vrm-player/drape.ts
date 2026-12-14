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
  const buffers = new Map<BufferAttribute, BufferAttribute>()
  let lined = false
  vrm.scene.traverse(obj => {
    if (!(obj instanceof Mesh)) return
    const materials = [obj.material].flat()
    if (materials.some(m => m.name === 'outfit lining')) lined = true
    if (!materials.some(m => m.name.startsWith('outfit '))) return
    buffers.set(obj.geometry.attributes.position, obj.geometry.attributes.normal)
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
    moving: number[], falloff: Float32Array, angle: Float32Array
  }[] = []
  for (const [p,n] of buffers) {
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
    sections.push({ p, n, positions:p.array.slice(), normals:n.array.slice(), moving, falloff, angle })
  }
  const hips = vrm.humanoid.getRawBoneNode('hips')!
  const anchorHeight = hips.getWorldPosition(new Vector3()).y
  const legs = (['left','right'] as const).map(s => ({
    hip:vrm.humanoid.getRawBoneNode(`${s}UpperLeg`)!,
    knee:vrm.humanoid.getRawBoneNode(`${s}LowerLeg`)!,
    direction:new Vector3(), start:new Vector3(), axis:new Vector3(), radius:0
  }))
  const old = new Vector3(), anchor = new Vector3(), delta = new Vector3()
  const inv = new Quaternion(), forward = new Vector3(), tmp = new Vector3()
  const side = new Follow(), depth = new Follow(), turn = new Follow()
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
      leg.radius = Math.min(radius*.40,leg.axis.length()*.22)
      leg.start.y += anchorHeight-bottom-drop
    }
    const twist = turn.lag * (.38+.62*loose)
    cage.solve(dt,side.lag,depth.lag,twist,legs)
    for (const {p,n,positions:pos,normals,moving,falloff,angle} of sections) {
      for (const i of moving) {
        const j = i*3, x = pos[j], z = pos[j+2], f = falloff[i]
        const a = twist*f, c = Math.cos(a), s = Math.sin(a)
        cage.sample(angle[i],tmp)
        p.setXYZ(i, x+tmp.x*f,pos[j+1]+tmp.y*f,z+tmp.z*f)
        const u = normals[j], v = normals[j+2]
        n.setXYZ(i,c*u+s*v,normals[j+1],c*v-s*u)
      }
      p.needsUpdate = n.needsUpdate = true
    }
  }
  return { update, reset() { ready = false } }
}
