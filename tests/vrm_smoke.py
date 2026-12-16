"""Exercise the public image, motion, library and WebM CLI with generated test data."""
import json
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

CLI = Path(__file__).resolve().parents[1] / 'skills/yourpet/scripts/pet.py'


def pet(*args):
    return json.loads(subprocess.check_output([sys.executable, CLI, *args]))


def check_mini(base):
    sys.path.insert(0, str(CLI.parent))
    from petgen.vrm_part_review import _review_page

    with _review_page(base) as page:
        page.evaluate("""() => {
          document.body.innerHTML = '<div data-avatar-overlay-size="mascot" style="--codex-pet-width:120px;width:var(--codex-pet-width)"></div>'
            + '<form style="position:absolute;margin:0;top:0;left:100px">'
            + '<div data-avatar-overlay-material-variant="quick-chat" data-avatar-overlay-hit-region="notification-composer" style="height:40px;width:80px"></div></form>'
          window.bar = document.querySelector('form')
          window.tray = document.createElement('div')
          tray.dataset.avatarOverlaySize = 'notification-tray'
          tray.style.cssText = 'position:absolute;top:52px;left:25px;width:160px;height:42px'
          document.body.append(tray)
        }""")
        for name in ('action-picker', 'mini-companion', 'vrm-host'):
            source = (CLI.parents[1]/'assets/runtime'/(name+'.js')).read_text('utf8')
            page.command('Runtime.evaluate', {'expression': source})
        page.evaluate("""async () => {
          const manifestURL = new URL('/manifest.json', location.href).href
          const manifest = await (await fetch(manifestURL)).json()
          window.session = await mountVrmPet({miniBar:true}, {manifest,manifestURL,outfit:'test'}, null)
          window.read = () => {
            session.pulse()
            return [document.querySelector('[data-petgen-companion]'), bar,
              document.querySelector('[data-petgen-action-picker]'), tray].map(e=>{
                const r = e.getBoundingClientRect()
                return [r.x,r.y,r.width,r.height]
              })
          }
        }""")
        # Both hands on the upright fixture should hang beside the hips.
        assert page.evaluate("""() => {
          const h = session.player.active.vrm.humanoid
          const point = name => {
            const bone = h.getNormalizedBoneNode(name)
            return bone.getWorldPosition(bone.position.clone())
          }
          return ['left', 'right'].every(side => {
            const s = point(side+'UpperArm'), e = point(side+'LowerArm'), w = point(side+'Hand')
            const upper = e.clone().sub(s), lower = w.clone().sub(e)
            const reach = upper.length() + lower.length()
            return s.y > e.y && e.y > w.y && Math.abs(w.z-s.z) < .15*reach
              && Math.abs(w.x-s.x) > .15*reach && upper.angleTo(lower) > .06
          })
        }""")
        assert page.evaluate("""() => {
          const box = document.createElement('input')
          box.dataset.avatarOverlayCompositionAutofocus = 'true'
          document.querySelector('[data-avatar-overlay-material-variant="quick-chat"]').append(box)
          box.value = session.player.snapshot().outfitId
          const enter = () => box.dispatchEvent(new KeyboardEvent('keydown', {
            key: 'Enter', bubbles: true, cancelable: true, composed: true
          }))
          const preserved = enter() && box.value === 'test'
          box.value = ''
          const untouched = enter()
          box.remove()
          return preserved && untouched
        }""")
        initial = np.array(page.evaluate('read'))
        for kind, x, y in [('mousePressed', 140, 42), ('mouseMoved', 190, 92), ('mouseReleased', 190, 92)]:
            page.command('Input.dispatchMouseEvent', dict(type=kind, x=x, y=y, button='left',
                         buttons=0 if kind=='mouseReleased' else 1, clickCount=1))
        moved = np.array(page.evaluate('read'))
        np.testing.assert_allclose(moved-initial, [[50,50,0,0]]*4)
        assert moved[3,1] > moved[1,1]+moved[1,3]
        after = page.evaluate("""async () => {
          document.querySelector('[data-avatar-overlay-size]').style.setProperty('--codex-pet-width','192px')
          await new Promise(requestAnimationFrame)
          return read()
        }""")
        assert after[0][2:] == [192, 208] and after[0][1] >= 0
        assert after[1][1] == after[0][1]+208 and after[2][2:] == [36,36]
        assert page.evaluate("""() => {
          const toggle = document.querySelector('[data-petgen-action-picker]').shadowRoot.querySelector('#open')
          toggle.click()
          const panel = document.querySelector('[data-petgen-action-popup]').getBoundingClientRect()
          const clear = read().every(([x,y,w,h]) => panel.right <= x || panel.left >= x+w ||
            panel.bottom <= y || panel.top >= y+h)
          toggle.click()
          return clear && panel.width > 0 && panel.height > 0 && panel.left >= 0 &&
            panel.top >= 0 && panel.right <= innerWidth && panel.bottom <= innerHeight
        }""")
        assert page.evaluate("""() => {
          const previous = tray
          tray = previous.cloneNode()
          tray.style.translate = ''
          tray.style.left = '0px'
          bar.style.left = '0px'
          tray.style.height = '65px'
          previous.replaceWith(tray)
          const [,b,,a] = read()
          if (previous.style.translate || a[0]+a[2]/2 !== b[0]+b[2]/2 || a[1] <= b[1]) return false
          session.dispose()
          return document.querySelector('form') === bar && bar.getBoundingClientRect().top === 0
            && !tray.style.translate && !document.querySelector('[data-petgen-companion],[data-petgen-action-picker]')
        }""")


        # Reuse the real model with two wardrobes and exercise the native overlay.
        assert page.evaluate("""async () => {
          const manifestURL = new URL('/manifest.json', location.href).href
          const manifest = await (await fetch(manifestURL)).json()
          manifest.outfits.test.label = 'Default'
          manifest.outfits.coat = {...manifest.outfits.test, label:'Coat'}
          manifest.outfits.second = {...manifest.outfits.test, label:'Default'}
          manifest.pets = [{id:'one', label:'One', outfits:['test','coat']},
                           {id:'two', label:'Two', outfits:['second']}]
          const session = await mountVrmPet({miniBar:true}, {manifest,manifestURL,outfit:'retired'}, null)
          document.querySelector('[data-petgen-action-picker]').shadowRoot.querySelector('#open').click()
          const menu = document.querySelector('[data-petgen-action-popup]').shadowRoot
          const items = () => Array.from(menu.querySelectorAll('#items button'))
          const enter = async label => {
            const button = items().find(item => item.textContent === label)
            if (!button) throw new Error('Missing menu entry: '+label)
            button.click()
            while(menu.querySelector('[aria-busy=true]')) await new Promise(requestAnimationFrame)
            return session.pulse()
          }
          const choose = () => menu.querySelector('#pet').click()
          try {
            if (session.pulse().outfitId !== 'test') return false
            const coat = items().find(item => item.textContent.endsWith('Coat'))
            await enter(coat.textContent)
            await session.player.play('wave')
            choose()
            const next = await enter('Two')
            if (next.outfitId !== 'second' || next.status !== 'idle' || next.petId !== 'two') return false
            if (items().some(i => i.textContent.endsWith('Coat')) || !items().some(i => i.textContent === 'Wave')) return false
            choose()
            const query = menu.querySelector('#query')
            query.value = 'One'
            query.dispatchEvent(new Event('input'))
            if (items().length !== 1) return false
            const first = await enter('One')
            return first.outfitId === 'coat' && first.petId === 'one' && !query.value
              && menu.querySelector('#items [aria-current=true]').textContent.endsWith('Coat')
          } finally {
            session.dispose()
          }
        }""")


def check_foot_contact(base):
    from petgen.vrm_part_review import OPEN_PLAYER, _review_page

    with _review_page(base) as page:
        page.evaluate(OPEN_PLAYER, 'test')
        page.evaluate((CLI.parents[1]/'assets/audit/hand_visibility.js').read_text('utf-8'))
        # Move a real skinned foot from clear ground into its neighbour.
        samples = page.evaluate("""async () => {
          const hip = reviewPlayer.active.vrm.humanoid.getNormalizedBoneNode('leftUpperLeg')
          const contacts = []
          for (let i=0; i<=32; i++) {
            hip.rotation.z = -i/100
            const [row] = await reviewHands({start:0, times:[0]})
            if (i===0 || i===32) {
              const world = reviewSkin()
              for (const {mesh} of reviewMeshes) {
                if (!mesh.isSkinnedMesh) continue
                const a=mesh.position.clone(), b=a.clone()
                for (const j of new Set(mesh.geometry.index.array)) {
                  mesh.getVertexPosition(j,a).applyMatrix4(mesh.matrixWorld)
                  if (world(mesh,j,b).distanceTo(a)>1e-9)
                    throw new Error('Review surface differs from the skinned mesh')
                }
              }
            }
            contacts.push(row.slice(6,8))
          }
          return contacts
        }""")
        assert samples[0] == [0, False], samples[0]
        assert any(0 < overlap < .2 and hit for overlap, hit in samples), samples


def check_raised_knee(root):
    """Re-project the same moving panel at two refresh intervals."""
    from petgen.sheet_model import register
    from petgen.vrm_library import build
    from petgen.vrm_part_review import OPEN_PLAYER, _review_page

    sheet = np.zeros((240, 480, 4), np.uint8)
    for x in (60, 180, 300, 420):
        for y in range(6, 114):
            r = 35 if x < 240 else 22 + y//5
            sheet[y, x-r:x+r] = [30, 115, 165, 255]
        sheet[126:234, x-10:x+10] = [120, 50, 80, 255]
    image, parts, model = root/'atlas.png', root/'atlas.json', root/'lined.vrm'
    Image.fromarray(sheet).save(image)
    register(image, parts)
    pet('image-model', '--parts', parts, '--output', model)
    release = build(root/'library', [('test', model)], [])
    with _review_page(Path(release['path'])) as page:
        page.evaluate(OPEN_PLAYER, 'test')
        change, drift = page.evaluate("""() => {
          const {vrm, drape} = reviewPlayer.active
          const panel = reviewSlots.find(s => s.material.name === 'outfit front').mesh
          const sample = dt => {
            drape.update(dt)
            return panel.geometry.attributes.position.array.slice()
          }
          const distance = (a,b) => a.reduce((d,x,i)=>Math.max(d,Math.abs(x-b[i])),0)
          const rest = sample(1/60)
          vrm.humanoid.getNormalizedBoneNode('leftUpperLeg').rotation.x = -1.45
          vrm.humanoid.getNormalizedBoneNode('leftLowerLeg').rotation.x = 1.45
          vrm.update(0)
          const raised = sample(1/60)
          return [distance(raised,rest), distance(raised,sample(1/30))]
        }""")
    assert change > .01 and drift < 1e-6, (change, drift)


def check_sleeve_fit(root, recipe, frames):
    """Reach across a jacket and then raise the cuff in front of the cheek."""
    from petgen import chat_review
    from petgen.vrm_part_review import OPEN_PLAYER, _review_page

    recipe['parts'][0]['thickness'] = .24
    recipe['parts'][1].update(sleeveClearance=True, thickness=.19, surface='cutout',
                              crop=[49, 44, 79, 85], placement=[49, 44, 30, 41])
    parts, model = root/'coat.json', root/'coat.vrm'
    parts.write_text(json.dumps(recipe))
    pet('image-model', '--parts', parts, '--output', model)
    for row, x in zip(frames, (92, 80, 66, 80, 92)):
        points = {joint['name']:joint for joint in row['observations'][0]['joints']}
        points['left_elbow'].update(x=80, y=69)
        points['left_wrist'].update(x=x, y=72)
    for elbow, wrist in [((94, 53), (95, 39)), ((78, 37), (64, 38)), ((78, 37), (64, 38))]:
        row = deepcopy(frames[-1])
        row.update(sourceFrameId=str(len(frames)), index=len(frames), ptsMs=row['ptsMs']+row['durationMs'])
        points = {joint['name']:joint for joint in row['observations'][0]['joints']}
        points['left_elbow'].update(x=elbow[0], y=elbow[1])
        points['left_wrist'].update(x=wrist[0], y=wrist[1])
        frames.append(row)
    observations, clip = root/'reach.json', root/'reach.vrma'
    observations.write_text(json.dumps(dict(schema='petgen-motion-reference-v1', frames=frames)))
    pet('vrm-reference-motion', '--observations', observations, '--model', model, '--output', clip)
    build = ('vrm-build', '--library', root/'library', '--model', 'test', model,
             '--action', 'reach', 'Reach', clip)
    original = pet(*build)
    video = dict(outfit='test', action='reach', frames=48, fps=30, terminalSampleSeconds=1.6)
    # The rendered hand starts below the eyes. A weak wrist and a
    # missing shoulder must stay out of the source comparison.
    wrists = chat_review.WristReview()
    start = {k: dict(y=y, score=1.) for k, y in
             [('left_eye', 24), ('right_eye', 26), ('left_shoulder', 53),
              ('left_wrist', 21), ('right_wrist', 19)]}
    wrists.observe(.041, start, .45)
    start['left_wrist']['score'] = .25
    wrists.observe(.08, start, .45)
    report = chat_review.inspect(Path(original['path']), video,
                                 face=[55, 24, 73, 26, 64, 35, 4, 4, 4], wrists=wrists)
    assert report['wristReview'] == dict(usable=[1, 0], aboveEyes=[1, 0], missed=[1, 0],
                                         extra=[0, 0], firstReviewSeconds=1/30)
    unfitted = report['dance']
    # The lowered sleeve cuts the jacket before its centre line does.
    assert report['needsReview'] and unfitted['firstArmTorsoIntersectionSeconds'] == 0
    assert unfitted['armTorsoIntersectionFrames'][0] > unfitted['forearmCrossingFrames'][0]
    assert unfitted['armHeadIntersectionFrames'][0] > 0
    assert unfitted['firstArmHeadIntersectionSeconds'] > unfitted['firstForearmCrossingSeconds']
    output = root/'reach-fit.vrma'
    pet('vrm-fit-motion', '--library', root/'library', '--revision', original['revision'],
        '--outfit', 'test', '--action', 'reach', '--front-contact', '--output', output)
    fitted = pet(*build, '--fit', 'test', 'reach', output)
    # A clear sleeve still needs review if the hand missed the eye line.
    reviewed = chat_review.inspect(Path(fitted['path']), video,
                                   face=[55, 24, 73, 26, 64, 35, 4, 4, 4], wrists=wrists)
    assert reviewed['dance']['firstReviewSeconds'] is None, reviewed
    assert reviewed['wristReview']['missed'] == [1, 0] and reviewed['needsReview'], reviewed
    with _review_page(Path(fitted['path'])) as page:
        page.evaluate(OPEN_PLAYER, 'test')
        page.evaluate((CLI.parents[1]/'assets/audit/hand_visibility.js').read_text('utf-8'))
        samples = page.evaluate('times=>reviewHands({action:"reach", start:0, times})',
                                [i/video['fps'] for i in range(video['frames'])])
        assert all(row[0] > 0 and row[5] < 1e-5 and not any(pair[0] for pair in row[9:12])
                   for row in samples), samples
        # The palm alone can clear the head while the cuff is still inside it.
        # Compare midpoint depth with the head's front plane in fixture pixels.
        depth = page.evaluate("""() => {
          const rig = reviewPlayer.active.vrm.humanoid
          const position = name => {
            const node = rig.getRawBoneNode(name)
            return node.getWorldPosition(node.position.clone())
          }
          const wrist = position('leftHand'), elbow = position('leftLowerArm')
          if (wrist.y <= position('leftUpperArm').y) throw Error('Missing raised hand')
          return ((wrist.z+elbow.z)/2-position('head').z)/wrist.distanceTo(elbow)
        }""")
        forearm = recipe['joints']['leftHand'][0] - recipe['joints']['leftLowerArm'][0]
        assert depth * forearm > recipe['imageSize'][1] * recipe['parts'][0]['thickness']/2

    with _review_page(Path(fitted['path'])) as page:
        page.evaluate(OPEN_PLAYER.replace("clock:'fixed'", "clock:'preview'"), 'test')
        assert page.evaluate("""async () => {
          const p = reviewPlayer, hand = p.active.vrm.humanoid.getRawBoneNode('leftHand')
          const wrist = () => hand.getWorldPosition(hand.position.clone())
          const neutral = wrist()
          await p.play('reach')
          if (wrist().distanceTo(neutral) > 1e-5) return false
          p.step(1.5)
          const high = wrist()
          await p.stop()
          if (wrist().distanceTo(high) > 1e-5) return false
          p.step(.1)
          const returning = wrist()
          if (returning.distanceTo(high) < .01 || returning.distanceTo(neutral) < .01) return false
          await p.play('reach')
          if (wrist().distanceTo(returning) > 1e-5) return false
          p.step(p.snapshot().duration)
          const last = wrist()
          p.step(1/60)
          if (p.snapshot().status !== 'idle' || wrist().distanceTo(last) > 1e-5) return false
          p.step(.4)
          return wrist().distanceTo(neutral) < .05
        }""")


def run(root):
    # The six labels give each rigid or articulated region its own visible pixels.
    owners = np.zeros((128, 128), np.uint8)
    owners[8:44, 46:82] = 1
    owners[44:85, 49:79] = 2
    joints = dict(hips=[64, 81], chest=[64, 55], head=[64, 36])
    chains = [['head'], ['hips', 'spine', 'chest']]
    for side, sign in [('left', 1), ('right', -1)]:
        arm = [side+bone for bone in ('UpperArm', 'LowerArm', 'Hand')]
        leg = [side+bone for bone in ('UpperLeg', 'LowerLeg', 'Foot')]
        joints.update(zip(arm, [[64+sign*x, 53] for x in (15, 31, 46)]))
        joints.update(zip(leg, [[64+sign*8, y] for y in (81, 99, 116)]))
        chains.extend([arm, leg])
        start, stop = (79, 116) if sign == 1 else (12, 49)
        owners[48:59, start:stop] = len(chains)-1
        x = 64 + sign*8
        owners[85:120, x-5:x+6] = len(chains)
    Image.fromarray(owners).save(root/'owners.png')
    rgba = np.zeros((128, 128, 4), np.uint8)
    rgba[owners > 0] = [68, 152, 210, 255]
    Image.fromarray(rgba).save(root/'front.png')
    parts = [dict(id=chain[0], owner=i, bones=chain, centerDepth=0, thickness=.08)
             for i, chain in enumerate(chains, 1)]
    recipe = dict(imageSize=[128, 128], front='front.png', ownerMask='owners.png',
                  joints=joints, parts=parts)
    (root/'parts.json').write_text(json.dumps(recipe))
    model, clip = root/'test.vrm', root/'test.vrma'
    pet('image-model', '--parts', root/'parts.json', '--output', model)

    frames = []
    for i, y in enumerate((53, 38, 21, 38, 53)):
        points = dict(nose=(64, 28), left_shoulder=(79, 53), right_shoulder=(49, 53),
                      left_hip=(72, 81), right_hip=(56, 81), left_elbow=(95, 53), left_wrist=(110, y))
        actor = dict(actorTrackId='solo', inferenceKind='detected-person',
                     joints=[dict(name=k, x=x, y=y, score=1.) for k, (x, y) in points.items()])
        frames.append(dict(width=128, height=128, shotId=0, sourceFrameId=str(i), index=i,
                           ptsMs=2000+200*i, durationMs=200, observations=[actor], detectionState='detected'))
    observations = root/'observations.json'
    observations.write_text(json.dumps(dict(schema='petgen-motion-reference-v1', frames=frames)))
    fit = pet('vrm-reference-motion', '--observations', observations, '--model', model, '--output', clip)
    assert fit['observedFrames'] == 5 and 'leftLowerArm' in fit['animationChannels'], fit
    library = root/'library'
    release = pet('vrm-build', '--library', library, '--model', 'test', model, '--action', 'wave', 'Wave', clip)
    fitted = root/'wave-fit.vrma'
    contact = pet('vrm-fit-motion', '--library', library, '--revision', release['revision'],
                  '--outfit', 'test', '--action', 'wave', '--front-contact', '--output', fitted)
    assert contact['clock']['lastCompletedTime'] == 1. and contact['sourceSha256'] == fit['sha256']
    assert not any(name.startswith('right') for name in contact['bonesChanged']), contact
    release = pet('vrm-build', '--library', library, '--model', 'test', model, '--action', 'wave', 'Wave', clip,
                  '--fit', 'test', 'wave', fitted)
    check_mini(Path(release['path']))
    check_foot_contact(Path(release['path']))
    for layout, idle_count in [('codex', 7), ('work-pets', 6)]:
        card = pet('vrm-card', '--library', library, '--revision', release['revision'],
                   '--outfit', 'test', '--id', 'sample', '--name', 'Sample', '--description', 'Wave',
                   '--output', root/layout, '--layout', layout)
        package = Path(card['directory'])
        metadata = json.loads((package/'pet.json').read_bytes())
        assert metadata['spriteVersionNumber'] == 2
        with Image.open(package/metadata['spritesheetPath']) as atlas:
            assert atlas.size == (1536, 2288)
            alpha = np.asarray(atlas.getchannel('A')).reshape(11, 208, 8, 192)
            occupied = alpha.any(axis=(1, 3))
            assert occupied.sum(axis=1).tolist() == [idle_count, 8, 8, 4, 5, 8, 6, 6, 6, 8, 8]
            assert not alpha[:, (0, -1), :, :].any() and not alpha[:, :, :, (0, -1)].any()
            assert np.any(alpha[9, :, 0] != alpha[9, :, 2])
    output = root/'wave.webm'
    video = pet('vrm-export', '--library', library, '--revision', release['revision'], '--outfit', 'test',
                '--action', 'wave', '--output', output, '--size', '256', '256', '--fps', '12')
    assert video['frames'] == 12 and video['terminalSampleSeconds'] == 1., video
    assert video['renderSize'] == [512, 512] and (video['width'], video['height']) == (256, 256)
    planes = subprocess.check_output(['ffmpeg', '-v', 'error', '-c:v', 'libvpx-vp9', '-i', output,
                                      '-vf', 'alphaextract', '-pix_fmt', 'gray', '-f', 'rawvideo', '-'])
    masks = np.frombuffer(planes, np.uint8).reshape(12, 256, 256) > 127
    assert masks.any(axis=(1, 2)).all() and not masks.all(axis=(1, 2)).any()
    assert np.any(masks[0] != masks[5]), 'No visible motion in the rendered alpha channel'
    check_sleeve_fit(root, recipe, frames)
    check_raised_knee(root)
    print(release['revision'], video['frames'], 'frames with moving silhouette')


if __name__ == '__main__':
    with TemporaryDirectory() as folder:
        run(Path(folder))
