clearance => {
  const player = reviewPlayer, vrm = player.active.vrm, h = vrm.humanoid
  const bone = name => h.getNormalizedBoneNode(name)
  const chest = bone('chest') || bone('spine')
  const height = player.active.bounds.max.y - player.active.bounds.min.y
  const axes = chest.matrixWorld.clone()
  const point = chest.position.clone()
  // The camera can turn. Measure contact along the torso's forward axis.
  const sides = ['left', 'right']
  const arms = sides.map(s => ['UpperArm','LowerArm','Hand'].map(k => bone(s+k)))
  player.scene.updateMatrixWorld(true)
  const world = reviewSkin()
  const groups = new Map()
  for (const k of ['hips','spine','chest','upperChest','neck','leftShoulder','rightShoulder','head','leftHand','rightHand']) {
    const b = h.getRawBoneNode(k)
    if (b) groups.set(b, k === 'head' ? 1 : k === 'leftHand' ? 2 : k === 'rightHand' ? 3 : 0)
  }
  // Include the moving fingers as well as rigid palms.
  for (const [b, type] of [...groups]) {
    if (type >= 2) b.traverse(child => groups.set(child, type))
  }
  sides.forEach((side,i)=>groups.set(h.getRawBoneNode(side+'LowerArm'),4+i))
  const surfaces = [[],[],[],[],[],[]]
  const seen = surfaces.map(()=>new Set())
  const silhouette = new Map()
  const center = player.active.bounds.getCenter(point.clone())
  for (const {mesh} of reviewMeshes) {
    if (!mesh.isSkinnedMesh) continue
    const indices = mesh.geometry.attributes.skinIndex, weights = mesh.geometry.attributes.skinWeight
    const role = mesh.skeleton.bones.map(b=>groups.get(b))
    const vertices = mesh.geometry.index?.array || Array.from({length:indices.count}, (_,i)=>i)
    for (const i of new Set(vertices)) {
      let strength = 0, owner
      for (let j=0;j<4;j++) {
        const weight = weights.getComponent(i,j)
        if (weight > strength) { strength = weight; owner=indices.getComponent(i,j) }
      }
      const p = world(mesh,i,point)
      // Keep one vertex per rest cell and dominant bone, including loose
      // hair, shoes and sleeves that do not participate in the hand solve.
      const cell = [p.x,p.y,p.z].map(x=>Math.round(x*80/height)).join(',')
      const sample = cell+':'+owner
      if (!silhouette.has(sample)) silhouette.set(sample,[mesh,i])
      const key = role[owner]
      if (key === undefined) continue
      const k = (key < 2 ? 130 : 255)/height
      const id = [p.x,p.y,p.z].map(n=>Math.round(n*k)).join(',')
      if (!seen[key].has(id)) {
        seen[key].add(id)
        surfaces[key].push([mesh,i])
      }
    }
  }
  if (!surfaces[0].length || surfaces.slice(2,4).some(cloud => !cloud.length))
    throw new Error('Front contact requires skinned torso and hand surfaces')
  const position = b => b.getWorldPosition(point.clone())
  const rotation = b => b.getWorldQuaternion(b.quaternion.clone())
  // A painted eye may move with an independent head or with the torso.
  // Follow the skinned surface in both cases.
  const eyeLevel = reviewEyeLevel(clearance?.face)
  const integrated = reviewMeshes.some(({mesh})=>mesh.material.name==='body front')
  // On a continuous, fingerless arm a palm as thick as the forearm is
  // long has no thin wrist at which to twist. Keep its round end intact.
  const mitt = arms.map(([,lower,hand],i) => {
    if (!clearance?.torsoContour || h.getRawBoneNode(sides[i]+'MiddleProximal')) return 0
    const radius = clearance.arms[i].at(-1)
    const length = position(lower).distanceTo(position(hand))
    return Math.min(1,Math.max(0, (radius/length-.5)*2))
  })
  const tips = arms.map(([,,hand],side)=>{
    const wrist = position(hand)
    const cloud = surfaces[side+2].map(([mesh,i])=>world(mesh,i,point.clone()).sub(wrist))
    cloud.sort((a,b)=>b.lengthSq()-a.lengthSq())
    return cloud.slice(0,Math.ceil(cloud.length*.1)).reduce((a,b)=>a.add(b),point.clone().setScalar(0))
        .normalize().applyQuaternion(rotation(hand).invert())
  })
  const facing = point.clone()
  const n=256, size=height/n
  const depth = new Float32Array(n*n)
  const index = p => {
    const x = Math.floor(p.x/size+n*.5), y = Math.floor(p.y/size+n*.5)
    return x<2 || x>=n-2 || y<2 || y>=n-2 ? -1 : x+n*y
  }
  function measure(){
    reviewSkin()
    axes.copy(chest.matrixWorld).invert()
    depth.fill(-Infinity)
    for (const cloud of surfaces.slice(0,2)) {
      for (const [mesh,i] of cloud) {
        const p=world(mesh,i,point).applyMatrix4(axes)
        const k=index(p)
        if (k>=0 && p.z>depth[k]) depth[k]=p.z
      }
    }
    return arms.map(([shoulder,elbow,hand],side)=>{
      const w=position(hand).applyMatrix4(axes)
      let delta = 0
      const cloud=surfaces[side+2]
      for (const [mesh,i] of cloud) {
        const p=world(mesh,i,point).applyMatrix4(axes)
        const k=index(p)
        if (k<0) continue
        let front=-Infinity
        for(let y=-2;y<=2;y++)for(let x=-2;x<=2;x++){
          const d=depth[k+x+y*n]
          if(d>front)front=d
        }
        delta=Math.max(delta,front-p.z+size)
      }
      // A gesture behind the avatar should stay behind it.
      return w.z>=-height*.025 ? delta : 0
    })
  }
  // Measure the posed shirt at several heights. Each row stores the outer
  // planes from the front to either flank in chest space. A wide hem then
  // constrains a lowered cuff without pushing a raised elbow away from the neck.
  const rows = 96, step = height/rows
  const normals = Array.from({length:13}, (_,j) => {
    const angle = j*Math.PI/24
    return [Math.sin(angle), Math.cos(angle)]
  })
  const stride = normals.length
  const torso = new Float32Array(2*rows*stride)
  // A sleeve can pass the shirt and still cut through the cheek. Include
  // directions under the chin so a rising cuff can slide along its slope.
  const headNormals = []
  for (let k=0; k<=6; k++) {
    const tilt = k*Math.PI/12
    const count = Math.round(10*Math.cos(tilt))
    for (let j=-count; j<=count; j++) {
      const yaw = j*Math.PI/(2*Math.max(1,count))
      headNormals.push(point.clone().set(
        Math.sin(yaw)*Math.cos(tilt), -Math.sin(tilt), Math.cos(yaw)*Math.cos(tilt)))
    }
  }
  const head = new Float32Array(headNormals.length)
  // The coarse contact grid can miss an edge between its sampled vertices.
  // Only widen the envelope on a side that failed triangle-level review.
  const margin = sides.map((_,i)=>size*(clearance?.headContacts?.[i] ? 1.3 : .55))
  function measureContours() {
    reviewSkin()
    axes.copy(chest.matrixWorld).invert()
    head.fill(-Infinity)
    for (const [mesh,i] of surfaces[1]) {
      const p = world(mesh,i,point).applyMatrix4(axes)
      // Back hair can hang past the waist. Only the forward surface
      // participates in a reach across the face.
      if (p.z<=0) continue
      for (let j=0; j<head.length; j++) head[j] = Math.max(head[j],headNormals[j].dot(p))
    }
    torso.fill(-Infinity)
    for (const [mesh,i] of surfaces[0]) {
      const p = world(mesh,i,point).applyMatrix4(axes)
      const row = Math.floor(p.y/step + rows*.5)
      if (row<0 || row>=rows) continue
      for (let j=0; j<stride; j++) {
        const [nx,nz] = normals[j]
        const offset = 2*(row*stride+j)
        torso[offset] = Math.max(torso[offset], nz*p.z-nx*p.x)
        torso[offset+1] = Math.max(torso[offset+1], nz*p.z+nx*p.x)
      }
    }
  }
  // Expand each measured section by the local sleeve radius. Include nearby
  // heights because the rim of a tilted cuff can touch a different row first.
  const bands = clearance?.torsoContour && clearance.arms.map(radii => radii.map(r => {
    const radius = r+size
    const offsets = Array.from({length:Math.ceil(radius/step)+1}, (_,k) => {
      const dy = Math.max(0,k-.5)*step
      return dy<radius ? Math.sqrt(radius*radius-dy*dy) : -Infinity
    })
    return {offsets, planes:new Float32Array(rows*stride)}
  }))
  function expandSleeve(side, outward) {
    for (const {offsets,planes} of bands[side]) {
      planes.fill(-Infinity)
      const span = offsets.length-1
      for (let y=0; y<rows; y++) {
        for (let other=Math.max(0,y-span); other<=Math.min(rows-1,y+span); other++) {
          const amount = offsets[Math.abs(y-other)]
          for (let j=0; j<stride; j++) {
            const value = torso[2*(other*stride+j)+(outward>0 ? 1 : 0)]
            const index = y*stride+j
            planes[index] = Math.max(planes[index], value+amount)
          }
        }
      }
    }
  }
  function sleeveTravel(probe, direction, outward, planes) {
    const y = Math.min(rows-1, Math.max(0,probe.y/step+rows*.5-.5))
    const lo = Math.floor(y), hi = Math.ceil(y)
    let distance = Infinity
    for (let j=0; j<stride; j++) {
      const [nx,nz] = normals[j]
      const a = planes[lo*stride+j], b = planes[hi*stride+j]
      if (!Number.isFinite(a) || !Number.isFinite(b)) return 0
      const gap = a+(b-a)*(y-lo)-nx*probe.x*outward-nz*probe.z
      if (gap<=0) return 0
      const closing = nx*direction.x*outward+nz*direction.z
      if (closing>0) distance = Math.min(distance,gap/closing)
    }
    return distance
  }
  function headTravel(probe, direction, radius, outward, alongArm) {
    // Let the elbow slide outward at the temple. Across the centre line
    // keep the wrist in front instead of pushing it to the opposite side.
    const flank = Math.max(0, Math.min(1,outward*probe.x/(.1*height)))
    // At full reach, pushing along the upper arm loses the entire correction
    // when its length is restored. Slide the elbow below the cheek while
    // leaving the wrist free to reach above the brow.
    direction.set(outward*flank*2.2, -.05-1.5*flank*(1-alongArm), 1).normalize()
    let distance = radius*.27
    for (let j=head.length-1; j>=0; j--) {
      const n = headNormals[j]
      const gap = head[j]+radius+size-n.dot(probe)
      if (gap<=0) return 0
      const closing = n.dot(direction)
      if (closing>0) distance = Math.min(distance,gap/closing)
    }
    return distance
  }
  // Project each sleeve section out of the chest in torso-local coordinates.
  // Keep room for the lining behind the elbow. Each pass restores both link
  // lengths, so a wide cuff cannot stretch the skeleton to reach a target.
  function clearSleeve(side, shoulder, joint, end, upperLength, lowerLength, sourceWrist, brow, restore) {
    const {radius, arms: profiles} = clearance
    const radii = profiles[side]
    const inv = axes.copy(chest.matrixWorld).invert()
    const origin = shoulder.clone().applyMatrix4(inv)
    const elbow = joint.clone().add(shoulder).applyMatrix4(inv)
    const wrist = end.clone().add(shoulder).applyMatrix4(inv)
    const goal = sourceWrist.clone().applyMatrix4(inv)
    const outward = Math.sign(origin.x)
    // Screen height is reliable across the face. In profile, using it alone
    // pulls the wrist backwards into the cheek as the torso leans forward.
    const up = point.clone().set(0,1,0).transformDirection(inv)
    const front = facing.z**2 / Math.max(1e-10, facing.x**2+facing.z**2)
    // A short shoulder-to-eye distance lets a folded forearm reach the
    // brow. Start preserving the requested height halfway up the forearm.
    // Fade across the face so the elbow can still pass under the chin.
    const sameSide = Math.min(1,Math.max(0,goal.x/origin.x))
    const lift = sameSide*Math.min(1,Math.max(0,(goal.y-origin.y-.5*lowerLength)/(.5*upperLength)))
    if (bands) expandSleeve(side, outward)
    // Recover only the cross-body component of a lowered reach. Keep raised
    // hands on the existing face-contact path and fade out at the shoulder.
    const recover = restore ? restore.weight*(1-sameSide)*Math.min(1,Math.max(0,(origin.y-goal.y)/upperLength)) : 0
    if (recover) goal.copy(restore.target).applyMatrix4(inv)
    const forearm = wrist.clone().sub(elbow).normalize()
    const projectedNormal = v => point.clone().set(-v.y,v.x,0).normalize()
    const upperNormal = projectedNormal(elbow.clone().sub(origin))
    const lowerNormal = projectedNormal(forearm)
    let headWeight = 0
    const change = point.clone(), probe = point.clone()
    for (let pass=0; pass<39; pass++) {
      if (pass===32 && !headWeight) break
      for (let i=0; i<radii.length; i++) {
        const t = i/(radii.length-1)
        probe.lerpVectors(elbow, wrist, t)
        const behind = Math.max(.15*radius, radii[i]-.38*radius) - probe.z
        if (behind>0) {
          elbow.z += behind*(1-t)
          wrist.z += behind*t
          probe.lerpVectors(elbow, wrist, t)
        }
        let gap
        if (bands) {
          // Spend reach on depth first, sliding outward near the flank.
          const flank = Math.min(1,Math.max(0,outward*probe.x/radius))
          change.set(outward*flank*flank,0,1+Math.max(0,probe.z/radius)).normalize()
          gap = sleeveTravel(probe,change,outward,bands[side][i].planes)
          if (gap<=0) {
            gap = headTravel(probe,change,radii[i],outward,t)
            headWeight = Math.max(headWeight,3*gap/radii[i])
          }
        } else {
          // Separately registered panels reserve space up to the shoulder.
          gap = radius + radii[i] - Math.hypot(probe.x, probe.z)
          const flank = Math.min(1, Math.max(0, outward*probe.x/(.9*radius)))
          change.set(outward*flank, 0, Math.max(.08, 1-flank+probe.z/radius)).normalize()
        }
        if (gap<=0) continue
        const amount = gap/((1-t)**2 + t**2)
        elbow.addScaledVector(change, (1-t)*amount)
        wrist.addScaledVector(change, t*amount)
      }
      // Recover both projected link directions before refining the height.
      if (headWeight && pass<28) {
        // A rigid sleeve can clear the cheek by dropping the wrist. Pull
        // back toward its projected position before restoring link lengths.
        const reach = lift*headWeight
        wrist.x += .32*reach*(goal.x-wrist.x)
        wrist.y += .53*reach*Math.max(0,goal.y-wrist.y)
        const upper = change.subVectors(elbow,origin).dot(upperNormal)
        elbow.addScaledVector(upperNormal,-.24*upper*headWeight)
        const lower = change.subVectors(wrist,elbow).dot(lowerNormal)
        wrist.addScaledVector(lowerNormal,-.64*lower*headWeight)
        elbow.addScaledVector(lowerNormal,.08*lower*headWeight)
      }
      // A broad cuff can slide down while clearing the temple. For a measured
      // high reach, relax the projected angles and recover just the lost
      // height. A side-on reach needs extra clearance passes before settling.
      if (brow && headWeight && pass>=28 && pass<38) {
        const strength = brow*lift*headWeight
        const heightGap = up.dot(probe.subVectors(goal,wrist))
        if (pass<35) wrist.y += (1-front)*strength*Math.max(0,goal.y-wrist.y)
        wrist.addScaledVector(up,front*strength*Math.max(0,heightGap))
      }
      // Keep the final settling passes free of cross-body pulls.
      if (recover && pass<24) {
        wrist.x += .22*recover*(goal.x-wrist.x)
        wrist.y += .37*recover*(goal.y-wrist.y)
      }
      // A moving elbow can overtake the wrist during contact. Keep the bend
      // on the source side before restoring length to avoid a sudden flip.
      change.subVectors(wrist, elbow)
      const shortfall = .75*lowerLength - change.dot(forearm)
      if (shortfall>0) {
        wrist.addScaledVector(forearm, shortfall)
        change.subVectors(wrist, elbow)
      }
      change.multiplyScalar(.5*(1-lowerLength/change.length()))
      wrist.sub(change)
      elbow.add(change).sub(origin).setLength(upperLength).add(origin)
    }
    wrist.sub(elbow).setLength(lowerLength).add(elbow)
    if (bands && brow) {
      // Depth clearance can consume the entire reach before the sleeve
      // even touches the head. Share the remaining height error between
      // the two rigid links, then check the actual skinned surfaces.
      const target = up.dot(wrist) + brow*up.dot(probe.subVectors(goal,wrist))
      const a = elbow.clone().sub(origin), b = wrist.clone().sub(elbow)
      for (let pass=0; pass<4; pass++) {
        const gap = target-up.dot(wrist)
        if (Math.abs(gap)<.01*size) break
        const da = up.clone().addScaledVector(a,-up.dot(a)/a.lengthSq())
        const db = up.clone().addScaledVector(b,-up.dot(b)/b.lengthSq())
        const limit = .35*upperLength
        const amount = Math.max(-limit,Math.min(limit,gap/(da.lengthSq()+db.lengthSq()+.04)))
        a.addScaledVector(da,amount).setLength(upperLength)
        b.addScaledVector(db,amount).setLength(lowerLength)
        elbow.copy(a).add(origin)
        wrist.copy(b).add(elbow)
      }
    }
    joint.copy(elbow.applyMatrix4(chest.matrixWorld)).sub(shoulder)
    end.copy(wrist.applyMatrix4(chest.matrixWorld)).sub(shoulder)
  }
  // Solve two rigid links in the plane transported from the source pose.
  // Spend reach on clearance first, reducing the lateral component if needed.
  function apply(arm, advance, side, [level, weight], restore){
    if (!clearance && advance<1e-6) return
    const [upper,lower,hand]=arm
    const u=position(upper), e=position(lower), w=position(hand)
    const saved=rotation(hand), a=e.distanceTo(u), b=w.distanceTo(e)
    const source=w.clone().sub(u)
    const target=source.clone().addScaledVector(facing,advance)
    // Track the approach and release as well as the high point. A wrist
    // just above the brow still needs the full shoulder-to-eye distance.
    // Blend from below the shoulder. Switching on only at the temple
    // makes a short arm jump most of its length in a single video frame.
    const approach = Math.min(1,Math.max(0,(level+1.65)/1.45))
    const brow = eyeLevel ? weight*approach*approach*(3-2*approach) : 0
    if (brow) {
      const reach = a+b
      const span = eyeLevel()-u.y
      const unit = level < 0 ? Math.max(span,.38*reach) : .38*reach
      const rise = Math.max(-.97*reach,Math.min(.97*reach,span+unit*level))
      // The clearance advance has a vertical component when leaning.
      // Compare to the original wrist before allocating any depth.
      if (rise > source.y || level <= 0) {
        const raised = target.clone()
        raised.y = 0
        raised.clampLength(0,Math.sqrt((.99*reach)**2-rise**2))
        raised.y = rise
        target.lerp(raised,brow)
        w.copy(u).add(target)
      }
    }
    const z=Math.min(target.dot(facing),.97*(a+b))
    if (target.length()>a+b) {
      target.addScaledVector(facing,-target.dot(facing))
      target.setLength(Math.sqrt((a+b)**2-z*z)).addScaledVector(facing,z)
    }
    const length=Math.max(Math.abs(a-b)+1e-7,Math.min(a+b,target.length()))
    const axis=target.normalize(), from=source.normalize()
    const swing=hand.quaternion.clone().setFromUnitVectors(from,axis)
    const bend=e.clone().sub(u)
    bend.addScaledVector(from,-bend.dot(from)).applyQuaternion(swing)
    const project=(a*a-b*b+length*length)/(2*length)
    const joint=axis.clone().multiplyScalar(project).addScaledVector(bend.normalize(), Math.sqrt(Math.max(0,a*a-project*project)))
    const end=axis.clone().multiplyScalar(length)
    if (clearance) clearSleeve(side, u, joint, end, a, b, w, brow, restore)
    const rotate=(node,x,y)=>{
      const change=node.quaternion.clone().setFromUnitVectors(x.normalize(),y.normalize())
      node.quaternion.copy(rotation(node.parent).invert().multiply(change).multiply(rotation(node)))
      node.updateMatrixWorld(true)
    }
    rotate(upper,e.sub(u),joint.clone())
    rotate(lower,position(hand).sub(position(lower)),end.sub(joint))
    hand.quaternion.copy(rotation(hand.parent).invert().multiply(saved))
    hand.updateMatrixWorld(true)
  }
  // A backward-folded mitt can disappear into its own sleeve in an otherwise clear pose.
  function alignHand([,lower,hand],side) {
    if (mitt[side]) {
      hand.quaternion.slerp(hand.quaternion.clone().identity(),mitt[side])
      hand.updateMatrixWorld(true)
    }
    const wrist = position(hand)
    const forearm = wrist.sub(position(lower)).normalize()
    const world = rotation(hand)
    const fingers = tips[side].clone().applyQuaternion(world).normalize()
    const bend = fingers.angleTo(forearm)
    const limit = Math.PI/3
    if (bend <= limit) return
    const swing = hand.quaternion.clone().setFromUnitVectors(fingers,forearm)
    swing.slerp(hand.quaternion.clone().identity(),limit/bend)
    hand.quaternion.copy(rotation(hand.parent).invert().multiply(swing).multiply(world))
    hand.updateMatrixWorld(true)
  }
  // A hand cleared against the torso can still land inside the opposite sleeve.
  // Measure the fitted pose, then let the caller ease the correction in time.
  function crossing([upper,lower,hand], side) {
    const wrist = position(hand)
    const reach = wrist.distanceTo(position(lower))
    const palm = wrist.addScaledVector(tips[side].clone().applyQuaternion(rotation(hand)), .16*reach)
    const [otherUpper,otherLower,otherHand] = arms[1-side].map(position)
    const radius = Math.min(.045*height,.43*reach)
    let clearance = 0
    for (const [start,end] of [[otherUpper,otherLower],[otherLower,otherHand]]) {
      const segment = end.clone().sub(start)
      const along = Math.max(0,Math.min(1,
          ((palm.x-start.x)*segment.x+(palm.y-start.y)*segment.y) /
          Math.max(1e-10,segment.x**2+segment.y**2)))
      const nearest = start.clone().addScaledVector(segment,along)
      const distance = Math.hypot(nearest.x-palm.x,nearest.y-palm.y)
      if (distance >= radius) continue
      const extra = nearest.z + Math.sqrt(radius**2-distance**2) - palm.z
      clearance = Math.max(clearance, Math.min(.55*reach,extra))
    }
    return clearance
  }
  // A length correction can take a tilted cuff through the face again.
  // Check the posed sleeve and fingers against the head. A broad,
  // fingerless palm can also fold back into the torso at full reach.
  const maxTurn = .2
  function clearSurface([upper,lower,hand],side) {
    const shoulder = position(upper), elbow = position(lower), wrist = position(hand)
    axes.copy(chest.matrixWorld).invert()
    if (Math.max(elbow.y,wrist.y)+.1*height < position(chest).y) return false
    let depth = 0, normal
    const lever = point.clone(), local = point.clone()
    for (const key of [4+side,2+side]) {
      for (const [mesh,i] of surfaces[key]) {
        const p = world(mesh,i,point)
        local.copy(p).applyMatrix4(axes)
        if (local.z<=0) continue
        let gap = Infinity, plane
        for (let j=head.length-1; j>=0; j--) {
          const distance = head[j]+margin[side]-headNormals[j].dot(local)
          if (distance<gap) { gap=distance; plane=headNormals[j] }
          if (gap<=depth) break
        }
        // A flared skirt can still catch the fingertips when the forearm
        // clears it. Check the posed palm after the final wrist rotation.
        if (integrated || key<4) {
          const row = Math.floor(local.y/step+rows*.5)
          const sign = Math.sign(local.x)
          let penetration = Infinity, flank
          for (let j=0; j<stride && row>=0 && row<rows; j++) {
            const [nx,nz] = normals[j]
            const surface = torso[2*(row*stride+j)+(sign>0 ? 1 : 0)]
            const d = surface + .7*size - nx*Math.abs(local.x) - nz*local.z
            if (d<penetration) { penetration=d; flank=j }
            if (penetration<=depth) break
          }
          if (flank!==undefined && penetration>Math.max(depth,gap)) {
            const [nx,nz] = normals[flank]
            gap = penetration
            plane = point.clone().set(sign*nx,0,nz)
          }
        }
        if (gap>depth) {
          depth=gap
          normal=plane
          lever.subVectors(key>=4 ? p : wrist,elbow)
        }
      }
    }
    if (!normal || depth < size/64) return false
    // Two angular derivatives of the separating distance. A rigid palm
    // follows its wrist while a point on the sleeve rotates about the elbow.
    const n = normal.clone().transformDirection(chest.matrixWorld)
    const a = elbow.sub(shoulder).cross(n)
    const b = lever.cross(n)
    const amount = depth/(a.lengthSq()+b.lengthSq()+size*size)
    const fixed = rotation(hand)
    const targets = [upper,lower].map((bone,i)=>{
      const delta = i===0 ? a : b
      const angle = Math.min(maxTurn,delta.length()*amount)
      return bone.quaternion.clone().setFromAxisAngle(delta.normalize(),angle).multiply(rotation(bone))
    })
    for (const [bone,q] of [[upper,targets[0]],[lower,targets[1]],[hand,fixed]]) {
      bone.quaternion.copy(rotation(bone.parent).invert().multiply(q))
      bone.updateMatrixWorld(true)
    }
    return true
  }
  function capture(saved) {
    arms.forEach(alignHand)
    let halfWidthSq = 0, halfHeight = 0
    // Record the sweep of the final skinned pose, relative to the same
    // stationary centre used for idle. A yaw cannot exceed the XZ radius.
    vrm.humanoid.update()
    player.scene.updateMatrixWorld(true)
    reviewSkin()
    if (bands) {
      // A cuff can start deep inside a large head. The angular step is
      // bounded, so keep solving each arm until its own surface clears.
      // A half-turn of full steps bounds work on an unreachable pose.
      const active = [true, true]
      for (let pass=0; pass*maxTurn<Math.PI; pass++) {
        for (let i=0; i<arms.length; i++) {
          if (active[i]) active[i] = clearSurface(arms[i],i)
        }
        if (!active.some(Boolean)) break
        vrm.humanoid.update()
        player.scene.updateMatrixWorld(true)
        reviewSkin()
      }
    }
    for (const [mesh,j] of silhouette.values()) {
      const p = world(mesh,j,point).sub(center)
      halfWidthSq = Math.max(halfWidthSq,p.x*p.x+p.z*p.z)
      halfHeight = Math.max(halfHeight,Math.abs(p.y))
    }
    const initial = arms.flatMap((chain,side) => chain.map((bone,j) => [bone,saved[side][j]]))
    const before = new Map(initial)
    const changed = []
    const values=motionFit.source.map(entry=>{
      const q=entry.target.quaternion.clone().normalize()
      if (q.angleTo(before.get(entry.target))>1e-5) changed.push(entry.bone)
      q.premultiply(entry.inverseParent).multiply(entry.sourceBasis).normalize()
      return q.toArray()
    })
    const extent = [Math.sqrt(halfWidthSq),halfHeight].map(d=>Math.ceil(2000*d/height)/1000)
    return {values,changed,extent}
  }
  window.frontBatch = ({times,distances,levels,checkCrossing}) => times.map((time,i)=>{
    if (time>motionFit.last) player.step(time-motionFit.last)
    motionFit.last=time
    if (Math.abs(player.snapshot().time-time)>1e-6) throw new Error('Source pose was skipped')
    player.scene.updateMatrixWorld(true)
    if (!distances) {
      const saved=arms.map(chain=>chain[2].quaternion.clone())
      arms.forEach(alignHand)
      vrm.humanoid.update()
      player.scene.updateMatrixWorld(true)
      const probes=measure()
      arms.forEach((chain,i)=>chain[2].quaternion.copy(saved[i]))
      return probes
    }
    if (bands) measureContours()
    facing.set(0,0,1).transformDirection(chest.matrixWorld)
    const saved=arms.map(chain=>chain.map(b=>b.quaternion.clone().normalize()))
    const original = bands && !checkCrossing && arms.map(chain=>position(chain[2]))
    arms.forEach((arm,side)=>apply(arm,distances[i][side],side,levels[i][side]))
    if (checkCrossing) {
      arms.forEach(alignHand)
      const offsets = arms.map(crossing)
      if (h.getRawBoneNode('leftMiddleProximal') || h.getRawBoneNode('rightMiddleProximal')) {
        // Finger flexion can move a fingertip behind the cheek after the
        // two-link adjustment. Recheck the skinned hand in its fitted pose.
        vrm.humanoid.update()
        player.scene.updateMatrixWorld(true)
        measure().forEach((gap, s) => { offsets[s] = Math.max(offsets[s], gap) })
      }
      arms.forEach((chain,side)=>chain.forEach((b,j)=>b.quaternion.copy(saved[side][j])))
      return offsets
    }
    const frame = {base:capture(saved)}
    // Pushing both wrists past wide sleeves can reverse them in projection.
    // Also try a second solve that preserves the source wrist separation.
    if (original) {
      const span = () => position(arms[0][2]).sub(position(arms[1][2])).setZ(0)
      const delta = span()
      const width = clearance.arms[0].at(-1)+clearance.arms[1].at(-1)
      const overlap = 1-delta.lengthSq()/(width*width)
      if (overlap>0) {
        const source = original[0].clone().sub(original[1]).setZ(0)
        const error = source.clone().sub(delta).clampLength(0,width).multiplyScalar(overlap)
        arms.forEach((chain,s)=>chain.forEach((b,j)=>b.quaternion.copy(saved[s][j])))
        player.scene.updateMatrixWorld(true)
        arms.forEach((arm,s)=>apply(arm,distances[i][s],s,levels[i][s],{
          weight:overlap,
          target:original[s].addScaledVector(error,s ? -.85 : .85)
        }))
        const adjusted = span()
        frame.reach = capture(saved)
        frame.order = Number(source.dot(delta)<0)-Number(source.dot(adjusted)<0)
        frame.gain = source.distanceTo(delta)-source.distanceTo(adjusted)
      }
    }
    arms.forEach((chain,side)=>chain.forEach((b,j)=>b.quaternion.copy(saved[side][j])))
    return frame
  })
  return {samples:surfaces.map(cloud=>cloud.length),height}
}
