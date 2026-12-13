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
    vec2 local = (pos-eye)*(1.-surprise*.115*iris)-petGaze*iris*petRadii.xy;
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
    float arc = mix(.26-.55*xx,-.145+.72*xx,joyLine)-.087*outer;
    float meeting = arc + .064*(upper+bottom-.10);
    float lid = mix(mix(-.96+1.14*xx,upper,.30),meeting,shut);
    float lower = mix(mix(1.02-1.28*xx,bottom,.24)-.18*max(0.,squint),meeting,shut*shut);
    float span = max(0.,.80-xx);
    lid -= .145*span*sin(shut*3.14159);
    lower -= .12*span*sin(shut*3.14159);
    float corner = smoothstep(.78,.97,abs(p.x))*smoothstep(.07,.53,shut);
    float covered = max(max(softEdge(p.y-lid,aa),softEdge(lower-p.y,aa)),smoothstep(.90,.998,shut));
    float taper = 1.-smoothstep(.47,.94,abs(p.x));
    // Soft shadow below the brow and along the moving edge of the lid.
    float fold = exp(-10.*pow(abs(p.y-lid+.19),2.))*taper;
    float cheek = smoothstep(.08,.87,p.y);
    vec3 shade = socket.rgb*(1.-vec3(.06,.18,.19)*fold-.025*smoothstep(.12,.90,-p.y));
    shade = mix(shade,vec3(1.,.28,.24),(.047+.085*smile)*cheek);
    float width = (.061+.093*weight+.054*outer)*taper;
    float line = softEdge(abs(p.y-lid)-width,aa)*taper;
    if (!petCompact) {
      float wing = softEdge(abs(p.y-lid+.86*(outer-.56))-.072,aa)*softEdge(abs(outer-.68)-.14,aa);
      float tip = softEdge(abs(p.y-lid+.89*(outer-.64))-.05,aa)*softEdge(abs(outer-.76)-.12,aa);
      line = max(line,max(wing,tip)*(1.-smoothstep(.60,.90,outer)));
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
    float halfWidth = mix(min(.68,rest),max(.58,min(.83,rest*.95)),smile);
    halfWidth += .24*petTension.y;
    float roundLip = max(petTension.w, surprise);
    halfWidth = mix(halfWidth, max(.21,rest*.28), roundLip);
    float x = m.x / halfWidth;
    float curve = max(0.,1.-x*x);
    float corner = mix(petCorners.x,petCorners.y,smoothstep(-.56,.56,x));
    float gap = (.67*joy+.27*surprise)*(1.-.67*petTension.z);
    float lip = mix((curve-.68)*.22*corner, .025, roundLip);
    float mid = lip+gap*.22*curve*(1.-surprise);
    float thickness = .03+gap*.55*mix(pow(curve,.65),sqrt(curve),roundLip);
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
    vec3 interior = mix(vec3(.22,.026,.043),vec3(.98,.26,.27),
                       softEdge(length((m-vec2(.0,mid+gap*.65))*vec2(.69,1.))-gap*.44,aa));
    float teeth = smoothstep(.18,.66,petTension.x)*smoothstep(.07,.19,gap);
    interior = mix(interior,vec3(1.,.89,.82),teeth*softEdge(m.y-mid-.016,aa));
    vec3 lips = mix(ink,interior,softEdge(edge+.075,aa)*smoothstep(.09,.36,gap));
    colour = mix(colour,lips,softEdge(edge,aa*.76));
    base = mix(base,colour,smoothstep(.0,.29,mood));
  }
  return base;
}
`

// A 3 x 2 sheet is registered against the original open eyes and mouth.
// The base map keeps its iris detail, hairline, silhouette and lighting.
const portraitShader = /* glsl */ `
uniform sampler2D petPaint;
uniform vec4 petMood;
uniform vec2 petLids;
uniform vec2 petTile;
uniform vec4 petEyes;
uniform vec2 petMouth;
uniform vec3 petRadii;
uniform vec2 petGaze;

vec3 facePaint(vec2 at) {
  return texture2D(petPaint,(petTile+clamp(at,.002,.998))/vec2(3.,2.)).rgb;
}

vec3 petExpression(vec3 base, vec2 uv) {
  vec2 size = vec2(textureSize(map,0));
  vec2 pos = uv * size;
  vec2 center = (petEyes.xy+petEyes.zw)*.5;
  vec2 h = normalize(petEyes.zw-petEyes.xy);
  mat2 axis = mat2(h.x,-h.y,h.y,h.x);
  vec2 eye = dot(pos-center,h)<0. ? petEyes.xy : petEyes.zw;
  vec2 local = (axis*(pos-eye))/petRadii.xy;
  float iris = 1.-smoothstep(.23,.70,length(local));
  base = mix(base,texture2D(map,uv-petGaze*iris*petRadii.xy/size).rgb,iris);
  float shut = eye.x < petEyes.z ? petLids.x : petLids.y;
  if (shut>.001 && length(local)<1.68) {
    // Slide the painted lashes over a stationary iris. The upper lid
    // travels farther, while the lower lid rises with the cheek.
    float happy = smoothstep(.38,.92,petMood.x);
    float x = local.x;
    float x2 = min(1.,x*x);
    float openTop = -.81+.54*x2;
    float meeting = mix(.27-.19*x2,-.09+.34*x2,happy);
    float top = mix(openTop,meeting,shut);
    float bottom = mix(1.07-.39*x2,meeting,shut);
    float cover = max(smoothstep(-.16,.03,top-local.y),
                      smoothstep(-.06,.12,local.y-bottom));
    float mask = 1.-smoothstep(1.02,1.32,length(local*vec2(.90,1.)));
    float dx = dot(eye-center,h)<0. ? -1. : 1.;
    float tileX = .52+dx*.221+x*.133;
    float travel = local.y-top;
    vec2 at = vec2(tileX,.648-.011*dx+(travel+meeting)*.112);
    // Sample only skin and the lash line. Bangs and the jaw stay on the base mesh.
    at.y = clamp(at.y,.562,.735);
    vec3 relaxed = texture2D(petPaint,(vec2(0.,1.)+at)/vec2(3.,2.)).rgb;
    vec3 smiling = texture2D(petPaint,(vec2(1.,1.)+at)/vec2(3.,2.)).rgb;
    vec3 lid = mix(relaxed,smiling,happy);
    float opacity = max(cover,smoothstep(.84,.99,shut));
    base = mix(base,lid,mask*opacity*smoothstep(.0,.18,shut));
  }
  float blush = 1.-smoothstep(.05,1.,length((local-vec2(.0,1.22))*vec2(.96,1.83)));
  base = mix(base,vec3(1.,.39,.39),blush*(.085*petMood.x+.10*petMood.y));
  vec2 m = axis*(pos-petMouth)/petRadii.x;
  vec2 at = vec2(.52,.802)+m*vec2(.12,.105);
  float region = 1.-smoothstep(.55,.95,length(m*vec2(1.,1.57)));
  if (region>0.) {
    vec3 lip = facePaint(at);
    // Retain thin rose lip lines after the desktop compositor downsamples.
    float red = max(0.,lip.r-lip.g-.17);
    lip *= 1.-min(.45,red*1.8);
    base = mix(base,lip,region);
  }
  return base;
}
`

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
  const tile = new Vector2()
  const portrait = paint && new Texture(await createImageBitmap(new Blob([paint], { type: 'image/png' })))
  if (portrait) {
    portrait.colorSpace = SRGBColorSpace
    portrait.flipY = false
    portrait.needsUpdate = true
  }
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
          petTile: { value: tile }, petPaint: { value: portrait },
          petMood: { value: mood }, petLids: { value: lids }, petGaze: { value: gaze }, petCompact: { value: compact },
          petBrow: { value: brow }, petSquint: { value: squint }, petCorners: { value: corners },
          petTension: { value: tension },
          petSocket: { value: socket }, petFitted: { value: !!socket },
        })
        // The generator uses the same texture for lit and shaded MToon paint.
        shader.fragmentShader = shader.fragmentShader
          .replace('void main()', (portrait ? portraitShader : faceShader) + '\nvoid main()')
          .replace('vec4 sampledDiffuseColor = texture2D( map, mapUv );',
                   '$&\n    sampledDiffuseColor.rgb = petExpression(sampledDiffuseColor.rgb, mapUv);')
          .replace('texture2D( shadeMultiplyTexture, shadeMultiplyTextureUv ).rgb;', 'sampledDiffuseColor.rgb;')
      }
      attached.add(mat)
    }
  })
  if (!attached.size) throw new Error('No generated front face material for these landmarks')
  const signals = new Map<string, (time: number) => number>()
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
    const smile = Math.max(reaction, tracked ? value('happy') : pulse(t, .55, 4.72, .82) + pulse(t, 8.1, 11.65, .8))
    const joy = Math.max(pulse(touch, .12, 1.72, .33), tracked ? value('aa') :
      pulse(t, 2, 4.1, .48) + .63 * pulse(t, 9.28, 10.72, .45))
    const lift = dancing ? value('surprised') : pulse(t, 5.52, 6.82, .36) * (1 - reaction)
    const surprise = tracked ? lift * joy : lift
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
      corners.setComponent(i, tracked && signals.has('mouthSmile'+side)
        ? Math.max(reaction,value('mouthSmile'+side))-value('mouthFrown'+side) : smile)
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
    if (portrait) {
      const frame = surprise > .52 ? 5 : joy > .46 ? 2 : smile > .3 ? 1 : 0
      tile.set(frame % 3, Math.floor(frame / 3))
    }
  }
  return { update, setMotion, dispose() {
    socket?.dispose()
    portrait?.dispose()
    portrait?.image.close()
  } }
}
