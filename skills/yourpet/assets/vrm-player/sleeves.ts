import { Quaternion, SkinnedMesh, Vector3 } from 'three'
import type { VRM, VRMHumanBoneName } from '@pixiv/three-vrm'

// Fit the resting arms once, after the first idle pose has been skinned.
// A cuff may be wider than the elbow and a hem wider than the shoulders.
export function settleSleeves(vrm: VRM, upper: Quaternion[]): void {
  const raw = (key: VRMHumanBoneName) => vrm.humanoid.getRawBoneNode(key)!
  const sides = ['left', 'right'] as const
  const trunk = ['hips', 'spine', 'chest', 'upperChest'] as const
  const roles = new Map(trunk.map(k => [raw(k), 0]))
  sides.forEach((side, i) => {
    roles.set(raw(`${side}LowerArm`), i+1)
    roles.set(raw(`${side}Hand`), i+1)
  })
  const torso: Vector3[] = [], cuffs: Vector3[][] = [[], []]
  vrm.scene.updateMatrixWorld(true)
  vrm.scene.traverse(mesh => {
    if (!(mesh instanceof SkinnedMesh)) return
    const { skinIndex, skinWeight } = mesh.geometry.attributes
    const group = mesh.skeleton.bones.map(b => roles.get(b))
    const weights = [0, 0, 0]
    for (const i of new Set<number>(mesh.geometry.index!.array)) {
      weights.fill(0)
      for (let j=0; j<4; j++) {
        const k = group[skinIndex.getComponent(i,j)]
        if (k !== undefined) weights[k] += skinWeight.getComponent(i,j)
      }
      const target = weights[0]>=.9 ? torso : weights[1]>=.8 ? cuffs[0] : weights[2]>=.8 ? cuffs[1] : null
      if (target) target.push(mesh.getVertexPosition(i, new Vector3()).applyMatrix4(mesh.matrixWorld))
    }
  })
  sides.forEach((side, i) => {
    const shoulder = raw(`${side}UpperArm`).getWorldPosition(new Vector3())
    const elbow = raw(`${side}LowerArm`).getWorldPosition(new Vector3())
    const wrist = raw(`${side}Hand`).getWorldPosition(new Vector3())
    const reach = shoulder.distanceTo(elbow) + elbow.distanceTo(wrist)
    const sign = i===0 ? 1 : -1
    const normals = Array.from({length:9}, (_,k) =>
      new Vector3(sign*Math.sin(k*Math.PI/16), 0, Math.cos(k*Math.PI/16)))
    // Cover the arm's vertical range with a few rows above the socket
    // and below the wrist. Include neighbouring rows for breathing motion.
    const step = .035*reach
    const row = (p: Vector3) => Math.round(-p.y/step)+3
    const rows = Array.from({length:Math.ceil(reach/step)+9}, () => new Float32Array(normals.length).fill(-Infinity))
    const v = new Vector3()
    for (const p of torso) {
      const band = rows[row(v.subVectors(p,shoulder))]
      if (!band) continue
      for (let j=0; j<normals.length; j++) band[j] = Math.max(band[j], v.dot(normals[j]))
    }
    const planes = rows.map((band,y) => band.map((d,k) =>
      Math.max(d, rows[y-1]?.[k] ?? -Infinity, rows[y+1]?.[k] ?? -Infinity)))

    // Rotate around the shoulder towards the nearest free side of the
    // most deeply embedded point. Favour forward travel over a wide stance.
    const turn = new Quaternion(), rotation = new Quaternion()
    const aim = new Vector3(), contact = new Vector3(), axis = new Vector3()
    for (const p of cuffs[i]) p.sub(shoulder)
    let remaining = .5
    for (let pass=0; pass<8 && remaining>0; pass++) {
      let deepest = 0
      for (const p of cuffs[i]) {
        const band = planes[row(v.copy(p).applyQuaternion(turn))]
        if (!band) continue
        let gap = Infinity, outward = normals[0]
        for (let j=0; j<normals.length; j++) {
          const distance = band[j] - v.dot(normals[j])
          if (distance < gap) { gap = distance; outward = normals[j] }
        }
        // Allow for angular sway in applyIdle, proportional to lever length.
        gap += .048*p.length()
        if (gap > deepest) { deepest = gap; aim.copy(outward); contact.copy(v) }
      }
      if (deepest < .001*reach) break
      aim.z += 1.45
      axis.crossVectors(contact,aim).normalize()
      const lever = v.crossVectors(axis,contact).dot(aim.normalize())
      const angle = Math.min(.12, remaining, deepest/Math.max(.2*reach, lever))
      turn.premultiply(rotation.setFromAxisAngle(axis,angle))
      remaining -= angle
    }
    upper[i].premultiply(turn)
  })
}
