import { Box3, BufferAttribute, DynamicDrawUsage, MathUtils, Matrix4, Mesh, Quaternion, SkinnedMesh, Vector3 } from 'three'
import type { Object3D } from 'three'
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

// The two painted panels, the folded rim and the lining need one continuous
// displacement field. Constrain that field on a cylinder in material space.
// The front/back texture seams therefore have no effect on the solution.
function panelField(radius: number, depth: number, top: number, bottom: number, hips: Object3D, anchor: number) {
  const columns = 48
  const across = Math.PI*(radius+depth)/columns
  const rows = Math.max(4,Math.ceil((top-bottom)/across))
  const cells = Array.from({length:columns*(rows+1)}, (_,i)=>({
    rest:new Vector3(), skin:new Vector3(), p:new Vector3(), base:new Matrix4(),
    bones:new Map<Matrix4,number>(), mass:0, pinned:i<columns, left:0, right:0,
    normal:new Vector3(), surface:new Vector3(), turn:new Quaternion(),
    blend:new Map<Vector3,number>(), residual:new Vector3(), travel:new Vector3(), previous:new Vector3()
  }))
  const poses = new Map<Object3D,{bind:Matrix4, transform:Matrix4}>()
  const delta = new Vector3(), frame = new Matrix4()
  const next = (i:number) => i%columns===columns-1 ? i-columns+1 : i+1
  function position(mesh:SkinnedMesh, i:number, x:number,y:number,z:number, left:number,right:number) {
    const {skinWeight,skinIndex} = mesh.geometry.attributes
    const u = MathUtils.euclideanModulo(Math.atan2(x/radius,z/depth)*columns/(2*Math.PI),columns)
    const v = Math.min(rows,(top-y)*rows/(top-bottom))
    const a = Math.floor(u)+columns*Math.min(rows-1,Math.floor(v))
    const f = u-Math.floor(u), g = v-Math.floor(a/columns)
    const b = next(a)
    const corners = [cells[a],cells[b],cells[a+columns],cells[b+columns]]
    const weights = [(1-f)*(1-g),f*(1-g),(1-f)*g,f*g]
    // After transferring the thigh influences only the two adjacent
    // torso joints remain. Average their weights on the simulation grid.
    for (let k=0;k<4;k++) {
      const c = corners[k]
      c.mass += weights[k]
      c.left += left*weights[k]
      c.right += right*weights[k]
      c.rest.addScaledVector(delta.set(x,y,z),weights[k])
      // Average the displacement actually sampled by this patch of fabric.
      // Each pair contributes to the same small stencil in every pose.
      for (let j=0;j<4;j++) {
        const q = corners[j].p
        c.blend.set(q,(c.blend.get(q) ?? 0)+weights[k]*weights[j])
      }
      for (let j=0;j<2;j++) {
        const amount = skinWeight.getComponent(i,j)*weights[k]
        if (!amount) continue
        const id = skinIndex.getComponent(i,j)
        const bone = mesh.skeleton.bones[id]
        let pose = poses.get(bone)
        if (!pose) {
          pose = {bind:mesh.skeleton.boneInverses[id],transform:new Matrix4()}
          poses.set(bone,pose)
        }
        const m = pose.transform
        c.bones.set(m,(c.bones.get(m) ?? 0)+amount)
      }
    }
    return {corners,weights}
  }
  type Cell = typeof cells[number]
  const links: {a:Cell,b:Cell,restLimitSq:number,limitSq:number}[] = []
  const tangent = new Vector3(), bitangent = new Vector3(), normal = new Vector3()
  function surfaceNormal(i:number, key:'rest'|'surface') {
    const before = i%columns===0 ? i+columns-1 : i-1
    const above = i<columns ? i : i-columns
    const below = i>=cells.length-columns ? i : i+columns
    tangent.subVectors(cells[next(i)][key],cells[before][key])
    bitangent.subVectors(cells[above][key],cells[below][key])
    return normal.crossVectors(tangent,bitangent).normalize()
  }
  function bind() {
    for (const c of cells) if (c.mass) {
      c.rest.divideScalar(c.mass)
      c.left /= c.mass
      c.right /= c.mass
      for (const [bone,w] of c.bones) c.bones.set(bone,w/c.mass)
      for (const [p,w] of c.blend) c.blend.set(p,w/c.mass)
    }
    for (let i=columns;i<cells.length;i++) {
      const a = cells[i]
      a.normal.copy(surfaceNormal(i,'rest'))
      for (const b of [cells[next(i)],cells[i-columns]]) {
        if (a.mass && b.mass) links.push({a,b,restLimitSq:a.rest.distanceToSquared(b.rest)*1.12**2,limitSq:0})
      }
    }
  }
  function settle(target:(p:Vector3,rest:Vector3,left:number,right:number)=>void,
                  project:(p:Vector3,rest:Vector3,spacing:number,previous?:Vector3)=>void,
                  advance:(fraction:number)=>void) {
    // Changing the step count as the knee rises causes a visible jump at
    // each threshold. Use the same angular subdivision through the swing.
    const steps = 10
    // Evaluate contact and material lengths *after* spine flexion, in
    // pelvis space. The upper seam follows the skinned bodice.
    frame.copy(hips.matrixWorld).invert()
    frame.elements[13] += anchor
    for (const [bone,{bind,transform}] of poses) {
      bone.updateWorldMatrix(true,false)
      transform.multiplyMatrices(frame,bone.matrixWorld).multiply(bind)
    }
    for (const {p,skin,rest,base,bones,mass,pinned,left,right,travel} of cells) {
      if (!mass) continue
      base.elements.fill(0)
      for (const [m,w] of bones) {
        for (let j=0;j<16;j++) base.elements[j] += m.elements[j]*w
      }
      skin.copy(rest).applyMatrix4(base)
      if (pinned) travel.copy(skin)
      else {
        target(travel,rest,left,right)
        travel.applyMatrix4(base)
      }
      travel.sub(rest).divideScalar(steps)
      p.copy(rest)
    }
    // A knee can pass through the panel between the bind pose and a high
    // kick. Sweep the obstacle and its fabric together before settling.
    // Preserve the stretch already carried by the skinned bodice.
    // Tension from spine flexion should not lift a relaxed hem.
    for (const link of links) {
      link.limitSq = Math.max(link.restLimitSq,link.a.skin.distanceToSquared(link.b.skin))
    }
    advance(0)
    for (let pass=0;pass<steps+4;pass++) {
      for (const {p,previous} of cells) previous.copy(p)
      if (pass<steps) {
        advance((pass+1)/steps)
        for (const {p,travel} of cells) p.add(travel)
      } else if (pass===steps) advance(1)
      for (let j=0;j<links.length;j++) {
        const {a,b,limitSq} = links[pass%2 ? links.length-1-j : j]
        const d = delta.subVectors(a.p,b.p).lengthSq()
        if (d<=limitSq) continue
        delta.multiplyScalar((1-Math.sqrt(limitSq/d))*(b.pinned ? 1 : .5))
        a.p.sub(delta)
        if (!b.pinned) b.p.add(delta)
      }
      for (const c of cells) if (c.mass && !c.pinned) project(c.p,c.rest,across,c.previous)
    }
    // Pull the correction back through the weighted bone axes. The
    // transpose avoids amplifying a nearly collapsed skin blend.
    for (const {p,skin,base,mass} of cells) if (mass) {
      const {x,y,z} = p.sub(skin)
      const m = base.elements
      p.set(x*m[0]+y*m[1]+z*m[2], x*m[4]+y*m[5]+z*m[6], x*m[8]+y*m[9]+z*m[10])
    }
    // Interpolation rounds off the contact at the kneecap. Project the
    // reconstructed surface and transfer only its remaining error.
    for (let pass=0;pass<2;pass++) {
      for (const {blend,rest,base,residual,mass,pinned} of cells) if (mass && !pinned) {
        delta.copy(rest)
        for (const [p,w] of blend) delta.addScaledVector(p,w)
        delta.applyMatrix4(base)
        project(residual.copy(delta),rest,across)
        const {x,y,z} = residual.sub(delta)
        const m = base.elements
        residual.set(x*m[0]+y*m[1]+z*m[2], x*m[4]+y*m[5]+z*m[6], x*m[8]+y*m[9]+z*m[10])
      }
      for (const {p,residual} of cells) p.add(residual.clampLength(0,.45*across))
    }
    for (const {p,rest,surface} of cells) surface.addVectors(rest,p)
    // Rotate the original detailed normals with the panel. Both sides of a
    // lined fold receive the same rotation and keep opposite facing.
    for (let i=columns;i<cells.length;i++) {
      const cell = cells[i]
      cell.turn.setFromUnitVectors(cell.normal,surfaceNormal(i,'surface'))
    }
  }
  const rotation = new Quaternion()
  function apply({corners,weights}: ReturnType<typeof position>, v:Vector3, n:Vector3) {
    let x=0,y=0,z=0,w=0
    for (let i=0;i<4;i++) {
      const c = corners[i], a = weights[i]
      v.addScaledVector(c.p,a)
      x += a*c.turn.x
      y += a*c.turn.y
      z += a*c.turn.z
      w += a*c.turn.w
    }
    n.applyQuaternion(rotation.set(x,y,z,w).normalize())
  }
  return {position,bind,settle,apply}
}

export function bindDrape(vrm: VRM) {
  // The generated shell, facing and lining share bind-space boundaries.
  // Displace coincident points identically before ordinary skinning, never
  // deform imported models that don't use this garment layout.
  const buffers = new Map<BufferAttribute, SkinnedMesh>()
  let lined = false
  vrm.scene.traverse(obj => {
    if (!(obj instanceof SkinnedMesh)) return
    const materials = [obj.material].flat()
    if (materials.some(m => m.name === 'outfit lining')) lined = true
    if (!materials.some(m => m.name.startsWith('outfit '))) return
    buffers.set(obj.geometry.attributes.position as BufferAttribute,obj)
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
  const hips = vrm.humanoid.getRawBoneNode('hips')!
  const anchorHeight = hips.getWorldPosition(new Vector3()).y
  const stretch = 1.12
  const waistY = bottom+drop
  const panelTop = vrm.humanoid.getRawBoneNode('upperChest')!.getWorldPosition(new Vector3()).y
  const panel = panelField(radius,halfDepth,panelTop,bottom,hips,anchorHeight)
  const sections: {
    cells: ReturnType<typeof panel.position>[], moving: number[],
    p: BufferAttribute, n: BufferAttribute, positions: ArrayLike<number>, normals: ArrayLike<number>
  }[] = []
  for (const [p,mesh] of buffers) {
    const n = mesh.geometry.attributes.normal as BufferAttribute
    const weights = mesh.geometry.attributes.skinWeight
    const moving: number[] = []
    const cells: ReturnType<typeof panel.position>[] = []
    for (let i = 0; i < p.count; i++) {
      if (p.getY(i)>=panelTop) continue
      moving.push(i)
      // Transfer the two generated thigh terms to the shared panel.
      // The renderer still carries the torso blend and pelvis motion.
      const left = weights.getZ(i), right = weights.getW(i)
      if (left+right>0) weights.setXYZW(i,weights.getX(i)+left+right,weights.getY(i),0,0)
      cells[i] = panel.position(mesh,i,p.getX(i),p.getY(i),p.getZ(i),left,right)
    }
    if (!moving.length) continue
    p.setUsage(DynamicDrawUsage)
    n.setUsage(DynamicDrawUsage)
    weights.needsUpdate = true
    sections.push({p,n,positions:p.array.slice(),normals:n.array.slice(),moving,cells})
  }
  panel.bind()
  // Measure the occupied volume, including loose trousers and projecting
  // shoes. The circumference of the skirt is independent of both.
  const legs = (['left','right'] as const).map(s => {
    const hip = vrm.humanoid.getRawBoneNode(`${s}UpperLeg`)!
    const knee = vrm.humanoid.getRawBoneNode(`${s}LowerLeg`)!
    const foot = vrm.humanoid.getRawBoneNode(`${s}Foot`)!
    const pivot = hip.getWorldPosition(new Vector3())
    const joint = knee.getWorldPosition(new Vector3())
    const sole = foot.getWorldPosition(new Vector3())
    const length = pivot.distanceTo(joint)
    const shoe = new Box3(), point = new Vector3()
    let thigh = 0, shin = 0
    vrm.scene.traverse(obj => {
      if (!(obj instanceof Mesh) || ![obj.material].flat().some(m => m.name.startsWith(s+'Leg '))) return
      const p = obj.geometry.attributes.position
      for (let i=0; i<p.count; i++) {
        point.fromBufferAttribute(p,i)
        if (point.y>=joint.y) {
          thigh = Math.max(thigh,Math.hypot(point.x-pivot.x,point.z-pivot.z))
        } else if (point.y<=sole.y+.24*length) {
          shoe.expandByPoint(point.sub(sole))
        } else {
          shin = Math.max(shin,Math.hypot(point.x-joint.x,point.z-joint.z))
        }
      }
    })
    const centre = shoe.getCenter(new Vector3())
    const extent = shoe.getSize(new Vector3()).multiplyScalar(.5)
    const corners = Array.from({length:8}, (_,i) =>
      new Vector3(i&1 ? 1 : -1, i&2 ? 1 : -1, i&4 ? 1 : -1).multiply(extent).add(centre))
    return {hip,knee,foot,length,thigh:thigh+.026*length,shin,
      socket:new Vector3(),bend:new Vector3(),calf:new Vector3(),inverseBoot:new Quaternion(),
      segments:[thigh+.026*length,shin].map(radius=>({radius,link:new Vector3(),start:new Vector3(),
        prior:new Vector3(),from:new Vector3(),rotation:new Quaternion(),lengthSq:0})),
      shoe, centre, extent, corners,
      ankle:new Vector3(), outward:new Vector3(), boot:new Vector3(),
      swing:new Quaternion(),plane:new Vector3(), support:0, lift:0,
      direction:new Vector3(), start:new Vector3(), axis:new Vector3(), radius:Math.min(radius*.40,length*.22),
      front:new Vector3(), lateral:new Vector3(), reach:0, normal:new Vector3()}
  })
  const old = new Vector3(), anchor = new Vector3(), delta = new Vector3()
  const inv = new Quaternion(), forward = new Vector3(), tmp = new Vector3()
  const rotation = new Quaternion()
  const side = new Follow(), depth = new Follow(), turn = new Follow()
  const down = new Vector3(0,-1,0)
  const cloth = new Vector3(), posed = new Vector3(), shift = new Vector3()
  const origin = new Vector3(), surface = new Vector3()
  let previousYaw = 0, ready = false

  let sweep = 1
  function advance(fraction:number) {
    sweep = fraction
    for (const leg of legs) {
      for (const lower of [false,true]) {
        const end = lower ? leg.calf : leg.axis
        const segment = leg.segments[lower ? 1 : 0]
        const {link,prior,from,start} = segment
        prior.copy(link)
        from.copy(start)
        start.copy(leg.socket)
        if (lower) start.add(leg.segments[0].link)
        const span = Math.hypot(end.x,end.z)
        const pitch = fraction*Math.atan2(span,-end.y)
        const length = end.length()
        const factor = span ? length*Math.sin(pitch)/span : 0
        link.set(end.x*factor,-length*Math.cos(pitch),end.z*factor)
        segment.lengthSq = end.lengthSq()
        segment.rotation.setFromUnitVectors(tmp.copy(prior).normalize(),shift.copy(link).normalize())
      }
    }
  }
  const radial = new Vector3()
  function projectPanel(vertex:Vector3,rest:Vector3,spacing:number,previous?:Vector3) {
    const moving = MathUtils.smoothstep(panelTop-rest.y,0,spacing)
    const padding = spacing*.28
    posed.copy(vertex)
    posed.y -= anchorHeight
    for (const leg of legs) {
      for (const {link,start,prior,from,rotation,lengthSq,radius} of leg.segments) {
        shift.subVectors(posed,start)
        shift.addScaledVector(link,-MathUtils.clamp(shift.dot(link)/lengthSq,0,1))
        const r = radius+padding
        if (shift.lengthSq()>=r*r) continue
        // Move the last separation normal with the segment. A vertex
        // driven deep into the knee must exit on the side it entered.
        if (previous) {
          radial.subVectors(previous,from)
          radial.y -= anchorHeight
          radial.addScaledVector(prior,-MathUtils.clamp(radial.dot(prior)/lengthSq,0,1))
          radial.applyQuaternion(rotation).normalize()
          const d = radial.dot(shift)
          if (d<.65*r) {
            posed.addScaledVector(radial,moving*(r-d))
            continue
          }
        }
        const gap = r-shift.length()
        posed.addScaledVector(shift.normalize(),moving*gap)
      }
      if (!leg.lift || sweep<1) continue
      shift.subVectors(posed,leg.boot).applyQuaternion(leg.inverseBoot)
      const box = leg.extent
      const gap = padding-Math.max(Math.abs(shift.x)-box.x,Math.abs(shift.y)-box.y,Math.abs(shift.z)-box.z)
      if (gap>0) posed.addScaledVector(leg.plane,moving*leg.lift*Math.min(spacing,leg.support-posed.dot(leg.plane)))
    }
    posed.y += anchorHeight
    vertex.copy(posed)
  }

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
      leg.socket.copy(leg.start)
      leg.bend.addVectors(leg.start,leg.axis)
      leg.direction.copy(leg.axis).normalize()
      // A loose panel follows the thigh's swing. Transferring twist around
      // the femur winds the hem into the knees during a crossing step.
      tmp.set(leg.direction.x,Math.min(leg.direction.y,-.12),leg.direction.z).normalize()
      leg.swing.setFromUnitVectors(down,tmp)
      leg.start.y += anchorHeight-bottom-drop
      // Work in the vertical plane of the raised thigh. A lateral step
      // lifts the side of the skirt even when the knee never moves forward.
      const spread = leg.direction.x * leg.start.x > 0 ? leg.direction.x : 0
      leg.front.set(spread,0,Math.max(leg.direction.z,0))
      leg.reach = leg.front.length()
      leg.front.normalize()
      leg.lateral.set(leg.front.z,0,-leg.front.x)
      leg.normal.copy(leg.front).multiplyScalar(Math.max(0,-leg.direction.y))
      leg.normal.y = leg.reach
      leg.normal.normalize()
      leg.ankle.copy(leg.foot.getWorldPosition(tmp)).sub(anchor).applyQuaternion(inv)
      leg.calf.subVectors(leg.ankle,leg.bend)
      leg.foot.getWorldQuaternion(rotation).premultiply(inv)
      leg.boot.copy(leg.centre).applyQuaternion(rotation).add(leg.ankle)
      leg.outward.set(leg.boot.x,0,leg.boot.z).normalize()
      leg.lift = MathUtils.smoothstep(Math.max(-leg.boot.z,Math.abs(leg.boot.x)-bands[waist]),0,leg.radius)
      if (leg.lift) {
        // Tilt the contact plane around the waist. A horizontal push at
        // the heel would stretch the rim by the full stride of the foot.
        const rootDepth = bands[waist]*Math.hypot(leg.outward.x,leg.outward.z*halfDepth/radius)
        const rootY = bottom+drop-anchorHeight
        leg.inverseBoot.copy(rotation).invert()
        // A top that ends at the hip socket cannot wrap around a distant
        // raised foot. Use the same stretch limit as the meridian tether.
        if (anchorHeight-bottom < leg.thigh) {
          shift.copy(leg.outward).multiplyScalar(rootDepth)
          shift.y = rootY
          shift.sub(leg.ankle).applyQuaternion(leg.inverseBoot)
          const reach = stretch*Math.hypot(drop,radius-bands[waist])
          leg.lift *= 1-MathUtils.smoothstep(leg.shoe.distanceToPoint(shift),.75*reach,reach)
        }
        let angle = 0, highest = -Infinity
        // Use the support of the rotated box. Its furthest point along a
        // tilted normal is often a toe corner, away from both axial radii.
        for (const corner of leg.corners) {
          tmp.copy(corner).applyQuaternion(rotation).add(leg.ankle)
          angle = Math.max(angle,Math.atan2(tmp.dot(leg.outward)-rootDepth,rootY-tmp.y))
          highest = Math.max(highest,tmp.y)
        }
        leg.lift *= MathUtils.smoothstep(highest+anchorHeight-bottom,-leg.radius,0)
        angle = Math.min(Math.PI/2,angle)
        leg.plane.copy(leg.outward).multiplyScalar(Math.cos(angle))
        leg.plane.y = Math.sin(angle)
        tmp.copy(leg.plane).applyQuaternion(leg.inverseBoot).multiply(leg.extent)
        leg.support = leg.boot.dot(leg.plane) + Math.abs(tmp.x)+Math.abs(tmp.y)+Math.abs(tmp.z) + .2*leg.radius
      }
    }
    const twist = turn.lag * (.38+.62*loose)
    cage.solve(side.lag,depth.lag,twist,legs)
    const lifting = legs.filter(leg=>leg.reach>.08)
    const folded = legs.filter(leg=>leg.lift>0)
    panel.settle((target,rest,left,right)=>{
      const {x,y,z} = rest
      const t = Math.max(0,(waistY-y)/drop)
      cage.sample(cage.coordinate(x,z),tmp)
      cloth.copy(rest).addScaledVector(tmp,t*t*(1.6-.6*t))
      posed.copy(cloth)
      if (y<anchorHeight+legs[0].thigh || lifting.length || folded.length) {
        for (let index=0; index<legs.length; index++) {
          const weight = index ? right : left
          if (!weight) continue
          const leg=legs[index]
          origin.set(leg.start.x,anchorHeight,leg.start.z)
          shift.subVectors(cloth,origin).applyQuaternion(leg.swing).add(origin).sub(cloth)
          posed.addScaledVector(shift,weight)
        }
        for (const leg of lifting) {
          const facing = x*leg.front.x+z*leg.front.z
          if (facing<=-.5*leg.radius) continue
          origin.set(leg.start.x,anchorHeight,leg.start.z)
          shift.subVectors(posed,origin)
          const t = MathUtils.clamp(shift.dot(leg.axis)/leg.axis.lengthSq(),0,1)
          const knee = leg.start.dot(leg.lateral)+leg.axis.dot(leg.lateral)
          // A long panel covers the full sweep from the knee to the shin.
          // Shifting the whole panel to the ankle can uncover the knee.
          // In a high bend the ankle can already be up at the short hem.
          // Cover the crossing shin as it enters the panel's vertical span.
          const calf = Math.max(MathUtils.smoothstep(anchorHeight-y,leg.length*.8,leg.length*1.4),
            MathUtils.smoothstep(leg.ankle.y+anchorHeight-y,-3*leg.radius,0)*
            MathUtils.smoothstep(leg.ankle.dot(leg.front),0,leg.length))
          const sweep = calf*(leg.ankle.dot(leg.lateral)-knee)
          const offset = shift.dot(leg.lateral)-t*leg.axis.dot(leg.lateral)
          const lateral = Math.abs(offset-MathUtils.clamp(offset,Math.min(0,sweep),Math.max(0,sweep)))
          // At deep flexion follow the closest section, not the full
          // height of the knee at every point along the waist.
          const gap = Math.max(leg.radius*1.38,leg.thigh)+t*Math.max(0,leg.axis.y)-shift.dot(leg.normal)
          if (gap<=0 || lateral>=3*leg.radius) continue
          const blend = (1-MathUtils.smoothstep(lateral,1.2*leg.radius,3*leg.radius))*
            MathUtils.smoothstep(facing,-.5*leg.radius,leg.radius)*MathUtils.smoothstep(leg.reach,.08,.32)*
            MathUtils.smoothstep(anchorHeight-y,-1.5*leg.radius,-.2*leg.radius)
          posed.addScaledVector(leg.normal,blend*gap)
        }
        // Either side of the garment can touch the upper thigh even
        // in a neutral stance. Keep the collar fixed above the sockets.
        for (const leg of legs) {
          origin.set(leg.start.x,anchorHeight,leg.start.z)
          shift.subVectors(posed,origin)
          const t = MathUtils.clamp(shift.dot(leg.direction),0,leg.length)
          shift.addScaledVector(leg.direction,-t)
          const gap = leg.thigh-shift.length()
          if (gap<=0) continue
          const blend = MathUtils.smoothstep(anchorHeight-y,-leg.thigh,-.2*leg.thigh)
          posed.addScaledVector(shift.normalize(),gap*blend)
        }
        // Carry the lining over the rotated shoe as the heel rises.
        for (const {plane,support,outward,radius:r,lift} of folded) {
          const lateral = Math.abs(outward.z*x-outward.x*z)
          const gap = support + anchorHeight*plane.y - posed.dot(plane)
          if (gap<=0 || lateral>5*r || cloth.dot(outward)<=0) continue
          const blend = lift*(1-MathUtils.smoothstep(lateral,1.6*r,5*r))*
            MathUtils.smoothstep(cloth.dot(outward),0,2*r)*
            MathUtils.smoothstep(bottom+drop-y,0,Math.min(drop*.5,2*r))
          posed.addScaledVector(plane,gap*blend)
        }
      }
      // Tether the panel to its own meridian on the waist ellipse.
      const scale = bands[waist]/Math.max(bands[waist],Math.hypot(x,z*radius/halfDepth))
      origin.set(x*scale,waistY,z*scale)
      shift.subVectors(posed,origin)
      const reach = stretch*rest.distanceTo(origin)
      target.copy(origin).add(shift.clampLength(0,reach))
    },projectPanel,advance)
    for (const {p,n,positions,normals,moving,cells} of sections) {
      for (const i of moving) {
        panel.apply(cells[i],tmp.fromArray(positions,3*i),surface.fromArray(normals,3*i))
        p.setXYZ(i,tmp.x,tmp.y,tmp.z)
        n.setXYZ(i,surface.x,surface.y,surface.z)
      }
      p.needsUpdate = n.needsUpdate = true
    }
  }
  return { update, reset() { ready = false } }
}
