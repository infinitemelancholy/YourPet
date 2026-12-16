import { MathUtils, Vector3 } from 'three'

// Distance projection follows PositionBasedDynamics/XPBD.cpp (MIT, see NOTICE).
// The simulation cage is independent of texture cuts and display mesh density.
const COUNT = 32
const TAU = Math.PI*2

export interface Thigh {
  start: Vector3
  axis: Vector3
  direction: Vector3
  radius: number
}

export function hemCage(radius: number, depth: number, waist: number, drop: number) {
  const rest = Array.from({length:COUNT}, (_,i) => {
    const a = TAU*i/COUNT
    return new Vector3(radius*Math.sin(a),-drop,depth*Math.cos(a))
  })
  const points = rest.map(p=>p.clone())
  const links = rest.flatMap((p,i) => {
    const anchor = new Vector3(p.x*waist/radius,0,p.z*waist/radius)
    const next = (i+1)%COUNT, bend = (i+2)%COUNT
    // Fixed waistband, adjacent links for stretch and second neighbours
    // for curvature. Both ends of the seam are linked through modulo COUNT.
    return [
      { a:points[i], b:anchor, mass:0, length:p.distanceTo(anchor), compliance:.00026, lambda:0 },
      { a:points[i], b:points[next], mass:1, length:p.distanceTo(rest[next]), compliance:.000027, lambda:0 },
      { a:points[i], b:points[bend], mass:1, length:p.distanceTo(rest[bend]), compliance:.00018, lambda:0 },
    ]
  })
  const direction = new Vector3()
  const offsets = rest.map(()=>new Vector3())

  function solve(dx: number, dz: number, yaw: number, legs: Thigh[]) {
    const c = Math.cos(yaw), s = Math.sin(yaw)
    const flare = Math.abs(yaw)*.21
    for (let i=0; i<COUNT; i++) {
      const {x,z} = rest[i]
      const side = MathUtils.smoothstep(x,-radius*.42,radius*.42)
      const reach = (leg: Thigh) => (leg.direction.x*x+leg.direction.z*z)/radius
      const lift = MathUtils.smoothstep(MathUtils.lerp(reach(legs[1]),reach(legs[0]),side),.09,.82)
      const spread = 1+flare+.15*lift
      points[i].set((c*x+s*z)*spread+dx,
        -drop+.18*drop*lift+radius*flare+.45*(dx*dx+dz*dz)/drop,
        (c*z-s*x)*spread+dz)
    }
    // This is a fresh pose projection, not an integration step. Use the
    // material's reference interval even on skipped or subdivided frames.
    const h = 1/60
    for (const link of links) link.lambda = 0
    for (let pass=0; pass<5; pass++) {
      for (const link of links) {
        const {a,b,mass,length} = link
        const distance = direction.subVectors(a,b).length()
        if (distance < 1e-7) continue
        const alpha = link.compliance/(h*h)
        const lambda = (length-distance-alpha*link.lambda)/(1+mass+alpha)
        link.lambda += lambda
        a.addScaledVector(direction,lambda/distance)
        if (mass) b.addScaledVector(direction,-lambda/distance)
      }
      // Project against each finite thigh capsule, including the knee.
      for (const point of points) for (const leg of legs) {
        direction.subVectors(point,leg.start)
        const t = MathUtils.clamp(direction.dot(leg.axis)/leg.axis.lengthSq(),0,1)
        const distance = direction.addScaledVector(leg.axis,-t).length()
        if (distance<leg.radius && distance>0) point.addScaledVector(direction,leg.radius/distance-1)
      }
    }
    for (let i=0; i<COUNT; i++) offsets[i].subVectors(points[i],rest[i])
  }

  function coordinate(x: number,z: number) {
    return MathUtils.euclideanModulo(Math.atan2(x/radius,z/depth)*COUNT/TAU,COUNT)
  }
  function sample(index: number, target: Vector3) {
    const i = Math.floor(index)
    return target.lerpVectors(offsets[i%COUNT],offsets[(i+1)%COUNT],index-i)
  }
  return {solve,coordinate,sample}
}
