import { Mesh, ShaderMaterial, SRGBColorSpace, Texture, Vector2, Vector3, Vector4 } from 'three'
import type { VRM } from '@pixiv/three-vrm'
import type { VRMAnimation } from '@pixiv/three-vrm-animation'

// Draw in the skinned front material's coordinates. The original face, hair,
// hands and lighting still go through the same depth and shading passes.
const faceShader = /* glsl */ `
uniform vec4 petEyes;
uniform vec2 petMouth;
uniform vec3 petRadii;
uniform vec4 petMood; // smile, mouth opening, surprise, brow lift
uniform vec2 petLids;
uniform vec2 petGaze;
uniform vec2 petBrow;
uniform vec2 petSquint;
uniform vec2 petCorners;
uniform sampler2D petSocket;
uniform sampler2D petPaint;
uniform bool petAuthored;
uniform vec3 petStyles[4];
uniform bool petFitted;
uniform vec4 petTension; // upper lip, lateral stretch, pressure, rounding
uniform bool petCompact;

float softEdge(float distanceToEdge, float aa) {
  return 1.0-smoothstep(-aa, aa, distanceToEdge);
}

vec3 petExpression(vec3 base, vec2 tex) {
  vec2 size = vec2(textureSize(map, 0));
  vec2 pos = tex*size;
  vec2 horizontal = normalize(petEyes.zw-petEyes.xy);
  mat2 axis = mat2(horizontal.x, -horizontal.y, horizontal.y, horizontal.x);
  vec2 eye = distance(pos, petEyes.xy) < distance(pos, petEyes.zw) ? petEyes.xy : petEyes.zw;
  vec2 p = (axis*(pos-eye))/petRadii.xy;
  vec2 m = axis*(pos-petMouth)/petRadii.x;
  float aa = clamp(0.60*fwidth(p.y), 0.018, 0.16);
  float smile = petMood.x, joy = petMood.y, surprise = petMood.z;
  bool first = eye.x < petEyes.z;
  float shut = first ? petLids.x : petLids.y;
  float squint = first ? petSquint.x : petSquint.y;
  float brow = first ? petBrow.x : petBrow.y;
  float outer = first ? -p.x : p.x;
  vec3 ink = vec3(.053,.016,.024);
  vec3 skin = texture2D(map,(petMouth+vec2(0.,-.48*petRadii.y))/size).rgb;
  if (petCompact) {
    float outward = sign(eye.x-petMouth.x);
    float inner = eye.x-outward*1.27*petRadii.x;
    skin = texture2D(map,vec2(inner,pos.y)/size).rgb*(.954-.05*outward*p.x);
  }
  // Move the painted eyebrow in its socket. Drawing a second stroke
  // above a closed lid leaves two eyebrows on illustrated characters.
  if (!petCompact && abs(brow)>.001 && p.y< -1.22 && p.y> -2.7) {
    float band = smoothstep(-2.65,-2.06,p.y)*(1.-smoothstep(-1.63,-1.22,p.y));
    float shift = brow*band*(1.-smoothstep(.51,.96,abs(p.x)))*(.14-.085*outer);
    base = texture2D(map,tex+vec2(0.,shift*petRadii.y/size.y)).rgb;
  }
  float flush = (smile*.23+joy*.10+surprise*.09)*(petCompact?.40:1.);
  float blush = length((p-vec2(sign(eye.x-petMouth.x)*.15,1.22))*vec2(.94,1.75));
  base = mix(base, vec3(1.,.25,.26), flush*(1.-smoothstep(.0,1.05,blush)));
  if (length(p)<1.68) {
    // Small saccades stay within the iris. Keep the existing catchlights.
    float iris = 1.-smoothstep(.28,.76,length(p));
    vec2 local = (pos-eye)*(1.-surprise*.025*iris)-petGaze*iris*petRadii.xy;
    base = mix(base, texture2D(map, (eye+local)/size).rgb, iris);
    float xx = min(1.,p.x*p.x);
    // The left half is skin reconstructed around the socket. Its alpha
    // excludes the fringe and frames. The right half encodes the two rims.
    vec4 socket = vec4(skin,1.-smoothstep(.95,1.20,length(p*vec2(.93,p.y>0. ? .86 : 1.))));
    float upper = -1.04+.65*xx-.08*outer;
    float bottom = 1.05-.65*xx;
    float weight = .20;
    if (petFitted) {
      socket = texture2D(petSocket,tex*vec2(.5,1.));
      socket.rgb = sRGBTransferEOTF(socket).rgb;
      vec3 shape = texture2D(petSocket,tex*vec2(.5,1.)+vec2(.5,0.)).rgb;
      upper = (shape.r-.5)*3.;
      bottom = (shape.g-.5)*3.;
      weight = shape.b;
    }
    float joyLine = smoothstep(.14,.91,smile);
    // A resting lid settles towards the lower rim. When the cheeks
    // rise, the two lids meet in an arch following the upper rim.
    float resting = .64-.46*xx-.055*outer;
    float laughing = .015+.58*xx-.076*outer;
    float lineWidth = .041+.065*weight;
    if (petAuthored) {
      vec3 relax = first ? petStyles[0] : petStyles[1];
      vec3 laugh = first ? petStyles[2] : petStyles[3];
      // A fringe or a flat stroke in a portrait can hide the curvature.
      // Retain the signed arc of the measured socket in that case.
      resting = mix(resting, .64+min(relax.x,-.34)*xx+relax.y*outer, .42);
      laughing = mix(laughing, .015+max(laugh.x,.50)*xx+laugh.y*outer, .42);
      lineWidth = mix(lineWidth,mix(relax.z,laugh.z,joyLine),.31);
    }
    float arc = mix(resting,laughing,joyLine);
    float rim = mix(bottom-.52,upper+.89,joyLine);
    float meeting = arc + .34*clamp(rim-arc,-.36,.36);
    // Close the remaining slit once it is narrower than the lash.
    float closure = mix(shut,1.,smoothstep(.69,.97,shut));
    float lid = mix(mix(-.89+.92*xx,upper,.47),meeting,closure);
    float lower = mix(mix(1.24-.88*xx,bottom,.47)-.18*max(0.,squint),meeting,closure*closure);
    float span = max(0.,.80-xx);
    lid -= .175*span*sin(closure*3.14159);
    lower += .09*span*sin(closure*3.14159);
    float corner = smoothstep(.78,.97,abs(p.x))*smoothstep(.07,.53,shut);
    float covered = max(max(softEdge(p.y-lid,aa),softEdge(lower-p.y,aa)),smoothstep(.91,.993,closure));
    float taper = 1.-smoothstep(.50,1.00,abs(p.x-.08*sign(eye.x-petMouth.x)));
    // Soft shadow below the brow and along the moving edge of the lid.
    float fold = exp(-10.*pow(abs(p.y-lid+.19),2.))*taper;
    float cheek = smoothstep(.08,.87,p.y);
    vec3 shade = socket.rgb*(1.-vec3(.06,.18,.19)*fold-.025*smoothstep(.12,.90,-p.y));
    shade = mix(shade,vec3(1.,.28,.24),(.047+.085*smile)*cheek);
    float width = (lineWidth+.036*outer)*sqrt(taper);
    float line = softEdge(abs(p.y-lid)-width,aa)*taper;
    if (!petCompact) {
      float sweep = mix(.54,1.1,joyLine);
      float wing = softEdge(abs(p.y-lid+sweep*(outer-.54))-.043,aa)*softEdge(abs(outer-.68)-.13,aa);
      float tip = softEdge(abs(p.y-lid+(sweep+.25)*(outer-.68))-.033,aa)*softEdge(abs(outer-.78)-.11,aa);
      line = max(line,max(wing,tip)*(1.-smoothstep(.72,.95,outer)));
    }
    float close = smoothstep(.0,.18,shut);
    base = mix(base,shade,smoothstep(.035,.88,socket.a)*max(covered,corner)*close);
    base = mix(base,ink,line*close*smoothstep(.04,.49,socket.a));
    float gleam = softEdge(length(p-vec2(-.14,-.16))-.125,aa);
    base = mix(base,vec3(1.),gleam*(1.-shut)*max(.58*smile,surprise));
  }

  float mood = max(max(max(smile,surprise),joy),max(max(petTension.x,petTension.w),length(petCorners)));
  if (mood>.001 && length(m)<max(1.65,petRadii.z/petRadii.x+.36)) {
    float rest = petRadii.z/petRadii.x;
    // Use the painted lip span for both axes. The jaw already moves the
    // chin in the mesh, so a rounded vowel needs no second vertical stretch.
    float radius = clamp(rest,.24,.68);
    float roundLip = max(petTension.w, surprise);
    float halfWidth = radius*(1.+.18*smile+.33*petTension.y);
    halfWidth = mix(halfWidth, max(.19,radius*.54), roundLip);
    float x = m.x / halfWidth;
    float curve = max(0.,1.-x*x);
    float corner = mix(petCorners.x,petCorners.y,smoothstep(-.56,.56,x));
    float opening = max(joy,.46*surprise)*(1.-.67*petTension.z);
    float gap = min(radius*.92,halfWidth*1.5)*opening;
    float lip = mix((curve-.68)*.125*corner, .016, roundLip);
    float mid = lip+gap*.12*curve*(1.-roundLip);
    float thickness = .023+gap*.5*mix(pow(curve,.71),sqrt(curve),roundLip);
    float edge = max(abs(m.y-mid)-thickness,abs(m.x)-halfWidth);
    vec3 mouthSkin = skin;
    float sourceLip = -.13*min(1.,pow(abs(m.x)/rest,2.));
    float clean = softEdge(abs(m.x)-max(.47,rest+.10),aa*2.4)*
                  softEdge(abs(m.y-.05-.7*sourceLip)-.40,aa*1.65);
    if (petCompact) {
      clean = softEdge(abs(m.x)-rest,aa*3.)*softEdge(abs(m.y-sourceLip)-.22,aa*3.);
      mouthSkin = mix(texture2D(map,vec2(pos.x,petMouth.y-.47*petRadii.y)/size).rgb,
                      texture2D(map,vec2(pos.x,petMouth.y+.39*petRadii.y)/size).rgb,
                      smoothstep(-.26,.2,m.y));
    } else if (rest>1.) {
      // Dark moustaches and a beard can overestimate the lip span.
      clean *= softEdge(abs(m.x)-1.01,.19)*softEdge(abs(m.y+.02*m.x*m.x)-.14,.06);
      mouthSkin = texture2D(map,vec2(pos.x,petMouth.y+.26*petRadii.y)/size).rgb;
    }
    vec3 colour = mix(base,mouthSkin,clean);
    float v = (m.y-mid)/max(gap,.05);
    float tongue = smoothstep(-.10,.14,v-.22*x*x);
    vec3 interior = mix(vec3(.37,.064,.082),vec3(.91,.24,.26),tongue);
    if (petAuthored) {
      // Transfer pigment from the two open mouths. Their pixel locations
      // can differ from the rig, so keep the continuous fitted lip contour.
      vec2 at = vec2(.52,.817)+vec2(x*.058,(m.y-mid)*.095);
      vec3 happy = texture2D(petPaint,(vec2(2.,0.)+at)/vec2(3.,2.)).rgb;
      vec3 roundMouth = texture2D(petPaint,(vec2(2.,1.)+at)/vec2(3.,2.)).rgb;
      vec3 paint = mix(happy,roundMouth,roundLip);
      interior = mix(interior,paint,.42*smoothstep(.05,.25,paint.r-paint.g));
    }
    float teeth = smoothstep(.18,.66,petTension.x)*smoothstep(.07,.19,gap);
    interior = mix(interior,vec3(1.,.89,.82),teeth*softEdge(m.y-mid-.016,aa));
    vec3 outline = mix(ink,vec3(.23,.062,.056),.64);
    vec3 lips = mix(outline,interior,softEdge(edge+.036,aa*.72)*smoothstep(.025,.16,gap));
    colour = mix(colour,lips,softEdge(edge,aa*.67));
    base = mix(base,colour,smoothstep(.01,.24,mood));
  }
  return base;
}
`

// Measure the ink in the two closed-eye portraits once. A portrait may
// have different bangs, eye spacing or skin tones from the fitted head.
// Only transfer curvature, slope and weight to the moving lash.
function lashStyles(image: ImageBitmap) {
  const size = image.width/3
  const canvas = document.createElement('canvas')
  canvas.width = 2*size
  canvas.height = size
  const ctx = canvas.getContext('2d')!
  ctx.drawImage(image,0,-size)
  const {data} = ctx.getImageData(0,0,canvas.width,size)
  function sample(tile: number, u: number) {
    const x = Math.round((tile+u)*size)
    const runs: {mid: number; width: number; score: number}[] = []
    let start = -1
    for (let y=Math.floor(.54*size); y<.76*size; y++) {
      const i = 4*(y*canvas.width+x)
      const ink = .3*data[i]+.55*data[i+1]+.15*data[i+2]<98
      if (ink && start<0) start=y
      if (!ink && start>=0) {
        const mid = (start+y)*.5/size, width = (y-start)/size
        if (width<.065) runs.push({mid,width,score:Math.abs(mid-.65)-Math.min(width,.022)})
        start=-1
      }
    }
    return runs.sort((a,b) => a.score-b.score)[0]
  }
  const styles: Vector3[] = []
  for (const tile of [0,1]) {
    for (const sign of [-1,1]) {
      const center = .52+.206*sign
      const [inner,mid,outer] = [-.06,0,.06].map(x => sample(tile,center+x*sign))
      if (!inner || !mid || !outer) {
        styles.push(new Vector3(tile ? .72 : -.55,-.087,.08))
        continue
      }
      const curve = (.5*(inner.mid+outer.mid)-mid.mid)*29
      const slope = (outer.mid-inner.mid)*7.
      styles.push(new Vector3(Math.max(-.86,Math.min(.86,curve)),Math.max(-.24,Math.min(.24,slope)),
                              Math.max(.052,Math.min(.15,mid.width*4))))
    }
  }
  return styles
}

function pulse(time: number, start: number, end: number, fade: number): number {
  const t = Math.min(1, Math.max(0, Math.min(time - start, end - time) / fade))
  return t * t * (3 - 2 * t)
}

export function blinkAt(time: number): number {
  const t = time % 19.4
  return Math.max(pulse(t, 1.77, 2.02, .099), pulse(t, 5.93, 6.18, .108),
    pulse(t, 6.26, 6.47, .095), pulse(t, 10.05, 10.36, .13),
    pulse(t, 13.29, 13.5, .094), pulse(t, 17.68, 17.99, .13))
}

export async function bindFace(vrm: VRM, points: number[], paint?: ArrayBuffer, socket?: Texture) {
  const portrait = paint && new Texture(await createImageBitmap(new Blob([paint], { type: 'image/png' })))
  if (portrait) {
    portrait.colorSpace = SRGBColorSpace
    portrait.flipY = false
    portrait.needsUpdate = true
  }
  const styles = portrait ? lashStyles(portrait.image) : Array.from({length:4},() => new Vector3())
  const mood = new Vector4(0, 0, 0, 0)
  const lids = new Vector2()
  const gaze = new Vector2()
  const brow = new Vector2()
  const squint = new Vector2()
  const corners = new Vector2()
  const tension = new Vector4()
  const attached = new Set<ShaderMaterial>()
  const lidTargets: ((value: Vector2) => void)[] = []
  vrm.scene.traverse(object => {
    if (!(object instanceof Mesh)) return
    for (const [index,name] of ['lidRight','lidLeft'].entries()) {
      const target = object.morphTargetDictionary?.[name]
      const weights = object.morphTargetInfluences
      if (target !== undefined && weights) lidTargets.push(value => { weights[target] = value.getComponent(index) })
    }
    for (const mat of [object.material].flat()) {
      if (!(mat instanceof ShaderMaterial) || attached.has(mat) || !['head front', 'body front'].includes(mat.name)) continue
      const compact = mat.name === 'body front'
      const key = mat.customProgramCacheKey.bind(mat)
      mat.customProgramCacheKey = () => key() + (portrait ? ':pet-portrait' : ':pet-face')
      const original = mat.onBeforeCompile.bind(mat)
      mat.onBeforeCompile = (shader, renderer) => {
        original(shader, renderer)
        Object.assign(shader.uniforms, {
          petEyes: { value: new Vector4().fromArray(points) },
          petMouth: { value: new Vector2().fromArray(points, 4) },
          petRadii: { value: new Vector3().fromArray(points, 6) },
          petPaint: { value: portrait },
          petMood: { value: mood }, petLids: { value: lids }, petGaze: { value: gaze }, petCompact: { value: compact },
          petBrow: { value: brow }, petSquint: { value: squint }, petCorners: { value: corners },
          petTension: { value: tension },
          petAuthored: { value: !!portrait }, petStyles: { value: styles },
          petSocket: { value: socket }, petFitted: { value: !!socket },
        })
        // The generator uses the same texture for lit and shaded MToon paint.
        shader.fragmentShader = shader.fragmentShader
          .replace('void main()', faceShader + '\nvoid main()')
          .replace('vec4 sampledDiffuseColor = texture2D( map, mapUv );',
                   '$&\n    sampledDiffuseColor.rgb = petExpression(sampledDiffuseColor.rgb, mapUv);')
          .replace('texture2D( shadeMultiplyTexture, shadeMultiplyTextureUv ).rgb;', 'sampledDiffuseColor.rgb;')
      }
      attached.add(mat)
    }
  })
  if (!attached.size) throw new Error('No generated front face material for these landmarks')
  const signals = new Map<string, (time: number) => number>()
  const muscles = vrm.expressionManager
  const sculpted = muscles?.getExpression('cheekPuff')
  function setMotion(motion?: VRMAnimation) {
    signals.clear()
    if (!motion) return
    for (const [name, track] of [...motion.expressionTracks.preset, ...motion.expressionTracks.custom]) {
      const curve = track.InterpolantFactoryMethodLinear()
      signals.set(name, time => curve.evaluate(time)[0])
    }
  }
  function update(time: number, dancing: boolean, touch: number) {
    const t = time % 13
    const reaction = pulse(touch, 0, 2.1, .26)
    const value = (name: string) => signals.get(name)?.(time) ?? 0
    const tracked = dancing && signals.size > 0
    // Keep the illustrated lips at rest between interactions. Brows, gaze and
    // blinks run on their own clock, including when a clip has no face track.
    const smile = Math.max(reaction, value('happy'))
    const joy = Math.max(pulse(touch, .12, 1.72, .33), value('aa'))
    const lift = dancing ? value('surprised') : pulse(t, 5.52, 6.82, .36) * (1 - reaction)
    const surprise = tracked ? lift * joy : 0
    const shut = Math.max(pulse(touch, .32, .95, .16), dancing ? 0 : pulse(t, 3.16, 3.61, .15),
      tracked ? value('blink') : blinkAt(time) * (1 - surprise))
    // Texture coordinates start at viewer left, the performer's anatomical right.
    lids.set(Math.max(shut, value('blinkRight')), Math.max(shut, value('blinkLeft')))
    for (const drive of lidTargets) drive(lids)
    const pair = (name: string) => .5*(value(name+'Right')+value(name+'Left'))
    for (const [i,side] of ['Right','Left'].entries()) {
      const raise = .52*value('browInnerUp')+.6*value('browOuterUp'+side)-value('browDown'+side)
      brow.setComponent(i, tracked ? raise : .52*lift)
      squint.setComponent(i, value('eyeSquint'+side)-value('eyeWide'+side))
      const liftCorner = tracked && signals.has('mouthSmile'+side)
        ? Math.max(reaction,value('mouthSmile'+side)) : smile
      corners.setComponent(i, liftCorner-value('mouthFrown'+side))
    }
    tension.set(pair('mouthUpperUp'),pair('mouthStretch'),pair('mouthPress'),
      Math.max(value('mouthPucker'),value('mouthFunnel')))
    if (tracked) {
      gaze.set(.22 * (value('lookLeft') - value('lookRight')), .17 * (value('lookDown') - value('lookUp')))
    } else {
      gaze.set(.12 * (pulse(t, .24, 1.9, .19) - pulse(t, 5.03, 6.89, .17)),
        .069 * (pulse(t, 7.25, 8.9, .24) - surprise))
    }
    mood.set(smile, joy, surprise, lift)
    if (muscles && sculpted) {
      // Always drive every bound channel, including neutral on action exit.
      // Each side uses the same timestamp as the pigment and aperture.
      for (const [i,side] of ['Right','Left'].entries()) {
        const closed = lids.getComponent(i)
        muscles.setValue('blink'+side, closed)
        muscles.setValue('eyeWide'+side, Math.max(surprise,value('eyeWide'+side))*(1-closed))
        muscles.setValue('eyeSquint'+side, value('eyeSquint'+side)*(1-closed))
        muscles.setValue('browOuterUp'+side, tracked ? value('browOuterUp'+side) : lift)
        muscles.setValue('browDown'+side, value('browDown'+side))
        muscles.setValue('cheekSquint'+side, Math.max(.55*smile,value('cheekSquint'+side)))
        muscles.setValue('mouthSmile'+side, Math.max(0,corners.getComponent(i)))
        muscles.setValue('mouthFrown'+side, Math.max(0,-corners.getComponent(i)))
        for (const key of ['mouthDimple','noseSneer','jaw','mouthLowerDown']) {
          muscles.setValue(key+side,value(key+side))
        }
      }
      muscles.setValue('aa',joy*(1-.67*tension.z))
      muscles.setValue('browInnerUp',tracked ? value('browInnerUp') : lift*.55)
      for (const key of ['cheekPuff','mouthPucker','mouthFunnel','jawForward']) muscles.setValue(key,value(key))
    }
  }
  return { update, setMotion, dispose() {
    socket?.dispose()
    portrait?.dispose()
    portrait?.image.close()
  } }
}
