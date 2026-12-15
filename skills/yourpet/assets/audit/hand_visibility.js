async facePoints => {
  // Instrument this review page only. Keep the player's skinning, alpha discard,
  // camera and depth test, including when a sleeve and hand share a material.
  const player = reviewPlayer
  const rig = player.active.vrm.humanoid
  document.getElementById('stage').style.cssText = 'width:232px;height:252px'
  player.resize()
  const sides = ['left', 'right']
  const hands = sides.map(side => rig.getRawBoneNode(side+'Hand'))
  const forearms = sides.map(side => rig.getRawBoneNode(side+'LowerArm'))
  const handBones = hands.map(hand => {
    const bones = new Set()
    hand.traverse(bone => bones.add(bone))
    return bones
  })
  const isolated = {value: false}
  const cuffs = {value: false}
  const patched = new Set()
  for (const {mesh, material} of reviewSlots) {
    if (patched.has(material)) continue
    patched.add(material)
    const indices = [...handBones, ...forearms.map(b => new Set([b]))].map(group =>
      mesh.skeleton?.bones.flatMap((b, i) => group.has(b) ? [i] : []) ?? [])
    const previous = material.onBeforeCompile.bind(material)
    material.customProgramCacheKey = () => 'palm-mask-' + material.uuid
    material.onBeforeCompile = (shader, renderer) => {
      previous(shader, renderer)
      shader.uniforms.isolateLimb = isolated
      shader.uniforms.showCuffs = cuffs
      const weight = indices.map(group => group.map(i =>
        `dot(skinWeight, vec4(equal(skinIndex, vec4(${i}.0))))`).join('+') || '0.0')
      const vertex = shader.vertexShader
      const fragment = shader.fragmentShader
      shader.vertexShader = 'varying vec4 limbWeight;\n' +
        vertex.slice(0, vertex.lastIndexOf('}')) + `limbWeight = vec4(${weight.join(',')});\n}`
      shader.fragmentShader = 'uniform bool isolateLimb, showCuffs; varying vec4 limbWeight;\n' +
        fragment.slice(0, fragment.lastIndexOf('}')) + `
          vec2 mask = step(vec2(.58), showCuffs ? limbWeight.zw : limbWeight.xy);
          if (isolateLimb && max(mask.x, mask.y) < .5) discard;
          gl_FragColor = vec4(mask, 0., 1.);
        }`
    }
    material.needsUpdate = true
  }

  const gl = player.renderer.getContext()
  const width = gl.drawingBufferWidth
  const data = new Uint8Array(width * gl.drawingBufferHeight * 4)
  function read() {
    gl.readPixels(0, 0, width, gl.drawingBufferHeight, gl.RGBA, gl.UNSIGNED_BYTE, data)
    let left = 0, right = 0, edge = false
    for (let i = 0; i < data.length; i += 4) {
      if (!data[i+3]) continue
      if (data[i] > 128) left++
      if (data[i+1] > 128) right++
      const x = (i/4) % width
      if (x === 0 || x === width-1 || i < 4*width || i >= data.length-4*width) edge = true
    }
    return [left, right, edge]
  }

  // Collect surfaces by skin ownership, including the palm, the sleeve
  // around the forearm and any hair rigidly attached to the head.
  const point = hands[0].position.clone()
  const vertices = []
  const eyeLevel = reviewEyeLevel(facePoints)
  const roles = new Map()
  const parts = []
  function surface(bones, owns) {
    const part = {box:player.active.bounds.clone(), faces:[], owns}
    for (const bone of bones) roles.set(bone,parts.length)
    parts.push(part)
    return part
  }
  const feet = sides.map(s => {
    const bones = []
    rig.getRawBoneNode(s+'Foot').traverse(child => bones.push(child))
    return surface(bones, (a,b,c)=>Math.min(a,b,c)>=.5)
  })
  const solid = (a,b,c)=>Math.min(a,b,c)>=.9
  const torso = surface(['hips','spine','chest','upperChest'].map(k=>rig.getRawBoneNode(k)),solid)
  const head = surface([rig.getRawBoneNode('head')],solid)
  // Exclude the blended elbow but keep the wrist seam, which a hand and
  // a sleeve can share even when neither bone owns the whole triangle.
  const arms = hands.map((hand,i) => {
    const bones = [forearms[i]]
    hand.traverse(node=>bones.push(node))
    return surface(bones, (a,b,c)=>a+b+c>2.4)
  })
  // Both hair and an accessory can share torso bones. Use their actual
  // material ownership to compare the two complete skinned surfaces.
  const accessory = {box:torso.box.clone(), faces:[]}
  const hair = {box:torso.box.clone(), faces:[]}
  const skirt = {box:torso.box.clone(), faces:[]}
  const legs = {box:torso.box.clone(), faces:[]}
  const names = reviewMeshes.map(({mesh})=>[mesh.material].flat()[0].name)
  const hasAccessory = names.some(name=>name.startsWith('rearAttachment '))
  const lined = names.includes('outfit lining')
  for (const {mesh} of reviewMeshes) {
    if (!mesh.isSkinnedMesh) continue
    const name = [mesh.material].flat()[0].name
    let group
    if (hasAccessory && name.startsWith('rearAttachment ')) group = accessory
    else if (hasAccessory && name.startsWith('hair ')) group = hair
    else if (lined && name.startsWith('outfit ')) group = skirt
    else if (lined && /^(left|right)Leg /.test(name)) group = legs
    const {skinIndex, skinWeight} = mesh.geometry.attributes
    const role = mesh.skeleton.bones.map(bone => roles.get(bone))
    const index = mesh.geometry.index.array
    const weights = [], positions = []
    for (const i of new Set(index)) {
      const w = weights[i] = Array(parts.length).fill(0)
      for (let j=0; j<4; j++) {
        const k = role[skinIndex.getComponent(i,j)]
        if (k !== undefined) w[k] += skinWeight.getComponent(i,j)
      }
    }
    function vertex(i) {
      if (!positions[i]) {
        positions[i] = point.clone()
        vertices.push([mesh,i,positions[i]])
      }
      return positions[i]
    }
    for (let i=0; i<index.length; i+=3) {
      const a=index[i], b=index[i+1], c=index[i+2]
      const u=weights[a], v=weights[b], w=weights[c]
      if (group) group.faces.push({points:[vertex(a),vertex(b),vertex(c)], box:group.box.clone()})
      for (let k=0; k<parts.length; k++) {
        if (!parts[k].owns(u[k],v[k],w[k])) continue
        parts[k].faces.push({points:[vertex(a),vertex(b),vertex(c)], box:player.active.bounds.clone()})
        break
      }
    }
  }

  const checkHair = accessory.faces.length>0 && hair.faces.length>0
  if (checkHair) parts.push(accessory, hair)
  const checkSkirt = skirt.faces.length>0 && legs.faces.length>0
  if (checkSkirt) parts.push(skirt, legs)

  // Partition once in the initial pose. Refit the bounds after skinning
  // every frame so a rotated sleeve stays inside its search volume.
  function partition(node) {
    const {faces,box} = node
    if (faces.length<=16) {
      node.points = [...new Set(faces.flatMap(f=>f.points))]
      return
    }
    box.makeEmpty()
    for (const face of faces) box.union(face.box)
    const {x,y,z} = box.getSize(point)
    const axis = x>y && x>z ? 'x' : y>z ? 'y' : 'z'
    const center = f=>f.box.min[axis]+f.box.max[axis]
    faces.sort((a,b)=>center(a)-center(b))
    const mid = Math.floor(faces.length/2)
    node.children = [faces.slice(0,mid),faces.slice(mid)].map(group=>({faces:group,box:box.clone()}))
    for (const child of node.children) partition(child)
  }
  function refit(node) {
    const {box,children} = node
    if (!children) return box.setFromPoints(node.points)
    return box.copy(refit(children[0])).union(refit(children[1]))
  }
  function skin() {
    for (const [mesh,i,p] of vertices) mesh.getVertexPosition(i,p).applyMatrix4(mesh.matrixWorld)
  }
  skin()
  for (const part of parts) {
    for (const face of part.faces) face.box.setFromPoints(face.points)
    partition(part)
  }

  function volume(box) {
    box.getSize(point)
    return point.x * point.y * point.z
  }
  function cuts(a, b) {
    for (let i=0; i<3; i++) {
      segment.subVectors(a[(i+1)%3], a[i])
      if (pierces(a[i], segment, 0, b[0], b[1], b[2])) return true
    }
    return false
  }
  function intersects(a,b) {
    if (!a.box.intersectsBox(b.box)) return false
    if (a.children && (!b.children || a.faces.length>=b.faces.length)) {
      return intersects(a.children[0],b) || intersects(a.children[1],b)
    }
    if (b.children) return intersects(a,b.children[0]) || intersects(a,b.children[1])
    for (const f of a.faces) {
      if (!f.box.setFromPoints(f.points).intersectsBox(b.box)) continue
      for (const g of b.faces) {
        if (f.box.intersectsBox(g.box.setFromPoints(g.points)) &&
            (cuts(f.points,g.points) || cuts(g.points,f.points))) return true
      }
    }
    return false
  }

  const start = point.clone(), segment = point.clone()
  const ab = point.clone(), ac = point.clone(), normal = point.clone()
  const offset = point.clone(), cross = point.clone()
  // Two-sided segment/triangle test. Exclude the endpoints and coplanar contact.
  function pierces(origin, direction, from, a, b, c) {
    ab.subVectors(b, a)
    ac.subVectors(c, a)
    normal.crossVectors(ab, ac)
    const denom = normal.dot(direction)
    if (denom === 0) return false
    offset.subVectors(origin, a)
    const t = -normal.dot(offset)/denom
    if (t<=from || t>=1) return false
    cross.crossVectors(offset, direction)
    const u = -ac.dot(cross)/denom, v = ab.dot(cross)/denom
    return u>=0 && v>=0 && u+v<=1
  }
  const lineBox = torso.box.clone()
  function pierced(node) {
    if (!node.box.intersectsBox(lineBox)) return false
    if (node.children) return node.children.some(pierced)
    // The sleeve can be sewn to the body at the elbow.
    return node.faces.some(f=>pierces(start,segment,.2,...f.points))
  }
  function contacts() {
    skin()
    for (const part of parts) refit(part)
    const [left,right] = feet
    const smaller = Math.min(volume(left.box),volume(right.box))
    if (!smaller) throw new Error('Expected two modeled foot surfaces for the chat review')
    const overlap = volume(left.box.clone().intersect(right.box))/smaller
    const crossings = sides.map((_,side)=>{
      forearms[side].getWorldPosition(start)
      hands[side].getWorldPosition(segment)
      lineBox.setFromPoints([start,segment])
      segment.sub(start)
      return pierced(torso)
    })
    return [overlap,intersects(left,right),crossings,
            arms.map(arm=>intersects(arm,head)),arms.map(arm=>intersects(arm,torso))]
  }

  const segments = sides.flatMap(side => ['UpperArm', 'LowerArm', 'UpperLeg', 'LowerLeg'].map(
    (bone, i) => [bone, ['LowerArm', 'Hand', 'LowerLeg', 'Foot'][i]]
      .map(key => rig.getNormalizedBoneNode(side+key))))
  const lengths = () => segments.map(([a,b]) =>
    a.getWorldPosition(a.position.clone()).distanceTo(b.getWorldPosition(b.position.clone())))
  const rest = lengths()
  function aboveEyes() {
    const level = eyeLevel(player.camera)
    return hands.map(hand=>hand.getWorldPosition(point).project(player.camera).y > level)
  }
  window.reviewHands = async ({action, start, times}) => {
    if (start === 0 && action) await player.play(action)
    return times.map((t, i) => {
      isolated.value = false
      const prev = action ? player.snapshot().time : (start+i-1)/15
      player.step(Math.max(0, t-prev))
      const [left, right, edge] = read()
      const drift = Math.max(...lengths().map((length, j) => Math.abs(length-rest[j])))
      isolated.value = true
      player.renderer.render(player.scene, player.camera)
      const [leftMask, rightMask] = read()
      let sleeves = null
      if (!action) {
        // An overlong outer layer can cover both sleeves while leaving palms visible.
        cuffs.value = true
        player.renderer.render(player.scene, player.camera)
        const [fullL, fullR] = read()
        isolated.value = false
        player.renderer.render(player.scene, player.camera)
        const [l, r] = read()
        cuffs.value = false
        sleeves = [l/Math.max(1, fullL), r/Math.max(1, fullR)]
      }
      const [overlap,hit,crossings,face,body] = contacts()
      const raised = action && eyeLevel ? aboveEyes() : null
      const surfaces = {}
      if (checkHair) surfaces.hairAttachment = intersects(accessory, hair)
      if (checkSkirt) surfaces.skirtLeg = intersects(skirt, legs)
      return [left, right, leftMask, rightMask, edge, drift, overlap, hit, sleeves, crossings, face, body, surfaces, raised]
    })
  }
  return [width, gl.drawingBufferHeight]
}
