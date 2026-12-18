"""Build a pet from character views and a video. Codex supplies intermediate art locally."""
from collections import Counter
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory

from . import project, vrm_library
from .project_lock import project_write_lock
from .windows_paths import native, plain


def _head_fit(standing, chin, source=None):
    """Report both ratios in crown-to-sole units, including explicit rig choices."""
    measured = round(float(standing['original']), 5) if standing else None
    if not source:
        if measured is None:
            source = 'template'
        else:
            source = 'reference' if round(measured, 3) == chin else 'stylized'
    info = dict(measured=measured, applied=chin, source=source)
    if standing:
        info['supportSides'] = standing['supportSides']
    return info


def _nested_duplicate(subject, other):
    """Recognize a second detector box around the same head and upper body."""
    x0, y0, x1, y1 = subject['bbox']
    a, b, c, d = other['bbox']
    if not (a <= x0 and b <= y0 and c >= x1 and d >= y1):
        return False
    height = y1 - y0
    if (c-a)*(d-b) < 2*(x1-x0)*height:
        return False
    # A second pair of feet can belong to a person standing behind the lead.
    joints = {j['name']: j for j in other['joints'] if j['score'] >= .3}
    if 'left_ankle' in joints or 'right_ankle' in joints:
        return False
    distances = {}
    for j in subject['joints']:
        k = j['name']
        if j['score'] >= .3 and k in joints:
            distances[k] = hypot(j['x']-joints[k]['x'], j['y']-joints[k]['y'])
    face = ('nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear')
    matches = sum(distances.get(k, height) < .05*height for k in face)
    return (matches >= 3
            and all(distances.get(s+'_shoulder', height) < .16*height for s in ('left', 'right'))
            and any(distances.get(s+'_wrist', height) < .08*height for s in ('left', 'right')))


def _one_subject(frames, track):
    """Allow missed detections, but never infer a switch between performers."""
    for row in frames:
        people = [p for p in row['observations'] if p.get('inferenceKind') == 'detected-person']
        if not people:
            continue
        if any(p.get('identityAmbiguous') for p in people):
            return False
        lead = [p for p in people if p['actorTrackId'] == track]
        if len(lead) != 1:
            return False
        if any(not _nested_duplicate(lead[0], p) for p in people if p is not lead[0]):
            return False
    return True


def _foreground_track(frames):
    """Follow one uninterrupted, central full-body subject past edge detections."""
    if len({row['shotId'] for row in frames}) != 1:
        return None
    # Score all visible people together. Several visitors must not look like
    # a single unobstructed solo just because the tracker changed their IDs.
    coverage = Counter()
    candidates = {}
    for row in frames:
        width, height = row['width'], row['height']
        for index, person in enumerate(row['observations']):
            if person.get('inferenceKind') != 'detected-person':
                continue
            joints = {j['name']: j for j in person['joints']
                      if j['score'] >= .3 and 0 <= j['x'] < width and 0 <= j['y'] < height}
            torso = [joints[k] for k in ('left_hip', 'right_hip', 'left_shoulder', 'right_shoulder')
                     if k in joints]
            if len(torso) < 3:
                continue
            x = sum(j['x'] for j in torso)/len(torso)
            y = sum(j['y'] for j in torso)/len(torso)
            track = person['actorTrackId']
            box = person['bbox']
            size = box[3] - box[1]
            candidates.setdefault(track, []).append((index, x, y, size))
            if (.2*width < x < .8*width and size >= .35*height
                    and ('left_ankle' in joints or 'right_ankle' in joints)
                    and ('left_knee' in joints or 'right_knee' in joints)):
                coverage[track] += 1
    if not coverage:
        return None
    track, hits = coverage.most_common(1)[0]
    path = candidates[track]
    count = len(frames)
    if hits < .9*count or sum(coverage.values())-hits > .1*count:
        return None
    if _one_subject(frames, track):
        # Pass the ID, not a manual observation map. Normal motion building
        # retains identity checks and timing through detection dropouts.
        return track, None
    if len(path) != count:
        return None
    # The box tracker flags near ties when people enter from the edge.
    # Require a continuous torso even at those frames and reject close passes.
    for i, (index, x, y, size) in enumerate(path):
        if i:
            _, px, py, prev_size = path[i-1]
            if hypot(x-px, y-py) > .12*min(size, prev_size):
                return None
        for j, other in enumerate(frames[i]['observations']):
            if j == index or other.get('inferenceKind') != 'detected-person':
                continue
            a, b, c, d = other['bbox']
            if a <= x <= c and b <= y <= d:
                return None
    return track, {row['sourceFrameId']: point[0] for row, point in zip(frames, path, strict=True)}


def _previous_artwork(projects, image_id, body, angles=None):
    """Reuse a design only for the same ordered views, even across different actions."""
    design = None
    for settings in sorted(projects.glob(image_id[:16] + '-*/chat.json')):
        folder = settings.parent
        saved = json.loads(settings.read_bytes())
        if 'revision' not in saved or saved.get('identity') or saved.get('rig') or (body and body != saved['body']):
            continue
        receipt = folder/'renders'/saved['revision']/'render.json'
        if not receipt.is_file():
            continue
        checks = json.loads(receipt.read_bytes())['checks']
        if checks.get('renderNeedsReview', checks['needsReview']):
            continue
        _, doc = project.load_project(folder)
        refs = {r['id']: r for r in doc['references']}
        sheet = refs[saved['sheet']]
        views = saved.get('sourceViews', {})
        if {k: refs[v]['sha256'] for k, v in views.items()} != (angles or {}):
            continue
        if (sheet['toolReceipt'] != 'chat-cutouts-v1' or not sheet['references']
                or sheet['references'][1:] != list(dict.fromkeys(views.values()))):
            continue
        source = refs[sheet['references'][0]]
        if source['role'] != 'character' or source['sha256'] != image_id:
            continue
        paint = refs[saved['paint']] if saved['paint'] else None
        profiles = refs[saved['profiles']] if saved.get('profiles') else None
        if any(r and r['references'] != [sheet['id']] for r in (paint, profiles)):
            continue
        identity = dict(sheet=sheet['sha256'], paint=paint and paint['sha256'], body=saved['body'],
                        profiles=profiles and profiles['sha256'], face=saved['face'], proportions=saved['proportions'])
        if design and design[0] != identity:
            return None
        design = (identity, folder, folder/sheet['path'], paint and folder/paint['path'],
                  profiles and folder/profiles['path'])
    return design


def _front_fit(image, body, proportions, source):
    """Measure the front before commissioning or registering the cutouts."""
    from .sheet_proportions import compact_outline, standing_reference
    from .sheet_rig import check_compact, check_landmarks, compact_skeleton, humanoid_skeleton

    if proportions:
        (check_compact if body == 'compact' else check_landmarks)(*proportions)
    if body == 'compact':
        from .image_model import source_points
        outline = compact_outline(image, proportions)
        if not outline:
            return dict(bodyFit=dict(source='unresolved'))
        base, (shoulder, end, reach), width, radius = outline
        # The silhouette gives the leg split and trunk size. Shoulder and
        # reach remain provisional until the individual arms are available.
        rest = compact_skeleton(1000*shoulder, 1000*end, 1000*reach, 1000*width, 1000*radius)
        joints = {name: point.tolist() for name, point in source_points(rest).items()}
        return dict(bodyFit=dict(source=source or 'silhouette', measuredBase=base,
                                 width=width, provisionalArms=not proportions),
                    skeleton=dict(height=1000, joints=joints))
    _, standing = standing_reference(image)
    chin = proportions[0] if proportions else round(float(standing['chin']), 3) if standing else .34
    return dict(headFit=_head_fit(standing, chin, source),
                skeleton=dict(height=1000, chin=chin, joints=humanoid_skeleton(chin, standing)))


def run(image, video=None, *, back=None, side=None, details=(), outer=None, region=None, rear_attachment=None,
        workspace=None, sheet=None, profiles=None, body=None, face=None, expressions=None,
        proportions=None, actor=None, selection=None, outfit_of=None, rig_of=None):
    from .motion_reference import analyze_project_motion
    from . import wardrobe

    image_id = project.sha256(image)
    supplied = {k: v for k, v in [('back', back), ('side', side), ('outer', outer), ('region', region)] if v}
    if rear_attachment:
        supplied['attachment'] = rear_attachment
    angles = {k: project.sha256(v) for k, v in supplied.items()}
    if angles.get('back') == image_id:
        raise ValueError('Use a separate rear view of the same character and outfit for --back')
    # Close-ups inform the artwork. Only the full views measure body shape.
    # Reordering a set of attachments must find the same design.
    extra = {project.sha256(path): path for path in details}
    for digest in (image_id, *angles.values()):
        extra.pop(digest, None)
    for digest in sorted(extra):
        role = 'detail-'+digest[:16]
        supplied[role] = extra[digest]
        angles[role] = digest
    if video is None:
        if any((outfit_of, rig_of, actor, selection, sheet, profiles, expressions, face, outer, region, rear_attachment)):
            raise ValueError('Use character views, body type and proportions here. Add --video for production options.')
        body = body or 'humanoid'
        fit = _front_fit(image, body, proportions, 'explicit' if proportions else None)
        required = ['video'] if back else ['back', 'video']
        views = {k: str(Path(path).resolve()) for k, path in dict(front=image, **supplied).items()}
        return dict(status='needs_'+required[0], required=required, imageSha256=image_id, body=body, views=views, **fit)
    video_id = project.sha256(video)
    key = image_id[:16] + '-' + video_id[:16]
    key += ''.join('-'+k[0]+v[:16] for k, v in angles.items() if not k.startswith('detail-'))
    if extra:
        key += '-d'+sha256(''.join(sorted(extra)).encode()).hexdigest()[:16]
    base = wardrobe.character(outfit_of) if outfit_of else None
    template = wardrobe.rig_template(rig_of) if rig_of else None
    if base:
        key += '-outfit-' + base['revision']
    if template:
        key += '-rig-' + template['revision']
    root = Path(workspace or project.DATA_ROOT/'projects'/key).resolve()
    if not (root/'project.json').exists():
        project.create_project(root, name=Path(image).stem)
    with project_write_lock(root):
        _, doc = project.load_project(root)
        settings = root/'chat.json'
        saved = json.loads(settings.read_bytes()) if settings.is_file() else {}
        identity = saved.get('identity')
        rig = saved.get('rig')
        if template:
            portrait = template['portrait']
            source = project.import_reference(root, portrait['png'], role='source')
            portrait['png'] = str(root / source['path'])
        if template and saved and template != rig:
            raise ValueError('Choose a separate workspace for a new skeleton')
        rig = rig or template
        if rig and (body == 'compact' or (proportions and proportions[0] != rig['chin'])):
            raise ValueError('A shared humanoid skeleton fixes the chin height')
        if base and saved and (not identity or identity['revision'] != base['revision']):
            raise ValueError('Choose a separate workspace for a new character or outfit')
        if identity or base:
            fixed = identity or base
            if body == 'compact' or face is not None or expressions:
                raise ValueError('An outfit inherits the humanoid body, face and expressions from its character')
            if proportions and proportions[::2] != fixed['proportions'][::2]:
                raise ValueError('An outfit can change only the hem in --proportions')
        views = saved.get('pendingViews', saved.get('sourceViews', {})).copy()
        refs = {r['id']: r for r in doc['references']}
        roles = angles.keys() | views.keys()
        if 'attachment' in roles and (not {'side', 'back'} <= roles or (body or saved.get('body')) == 'compact'):
            raise ValueError('--rear-attachment requires --back and --side on a humanoid outfit')
        if {'region', 'outer'} <= roles:
            raise ValueError('Choose one source for the outer layer')
        for name in angles.keys() & views.keys():
            if angles[name] != refs[views[name]]['sha256']:
                raise ValueError('Choose a new workspace to replace an existing character view')
        for kind, digest in (('character', image_id), ('motion', video_id)):
            if any(r['role'] == kind and r['origin'] in ('uploaded', 'linked')
                   and r['id'] not in views.values() and r['sha256'] != digest
                   for r in doc['references']):
                raise ValueError('This workspace belongs to different attachments')
        art = project.import_reference(root, image, role='character')
        clip = project.import_reference(root, video, role='motion')
        context = dict(workspace=str(root), image=str(root/art['path']), video=str(root/clip['path']))
        for angle, path in supplied.items():
            if angle in views:
                continue
            descriptor = angle in ('region', 'attachment')
            view = project.import_reference(root, path, role='descriptor' if descriptor else 'character')
            views[angle] = view['id']
            refs[view['id']] = view
        sources = list(dict.fromkeys([art['id'], *views.values()]))
        if base and not identity:
            identity = wardrobe.freeze(root, base)
        # Keep the previous render and its source list intact while a
        # supplemented set of views awaits matching artwork.
        matching_sheet = saved.get('sheet') and views == saved.get('sourceViews', {})
        if saved.get('sheet') and not matching_sheet:
            project.write_json(settings, dict(saved, pendingViews=views))
        elif not saved.get('sheet') and (views or identity or rig):
            project.write_json(settings, dict(sourceViews=views, identity=identity, rig=rig,
                                              body=body or saved.get('body', 'humanoid')))
        # A reviewed sheet can already contain the back. An earlier sheet
        # made without the new references cannot substitute for that view.
        if 'back' not in views and ('outer' in views or 'region' in views or not (sheet or matching_sheet)):
            return dict(status='needs_back', required=['back'])
        context['views'] = dict(front=context['image'], **{k: str(root/refs[v]['path']) for k, v in views.items()})
        if 'region' in views:
            context['outerRegion'] = json.loads(Path(context['views'].pop('region')).read_bytes())
            context['views']['outer'] = context['views']['back']
        if 'attachment' in views:
            context['rearAttachment'] = json.loads(Path(context['views'].pop('attachment')).read_bytes())
        if rig:
            context['rigRevision'] = rig['revision']
        if identity:
            context['characterRevision'] = identity['revision']
        analysis = root/'motion'/video_id
        result = analysis/'observations.json'
        record = analysis/'analysis.json'
        if not (record.is_file() and result.is_file() and
                json.loads(record.read_bytes())['digest'] == project.sha256(result)):
            analysis.mkdir(parents=True, exist_ok=True)
            info = analyze_project_motion(root, clip['id'], result)
            project.write_json(record, dict(digest=project.sha256(result), **info))
        report = json.loads(result.read_bytes())
        if report['sourceSha256'] != clip['sha256']:
            raise ValueError('Motion observations belong to another video')
        tracks = Counter(person['actorTrackId'] for row in report['frames'] for person in row['observations']
                         if person.get('inferenceKind') == 'detected-person')
        context.update(observations=str(result), tracks=dict(tracks), frames=report['frameCount'])
        if not tracks:
            raise ValueError('No tracked person in this video. Inspect the input and detection report')
        face_source = 'explicit' if face is not None else None
        proportion_source = 'explicit' if proportions is not None else None
        if workspace is None and not identity and not rig and not saved and not sheet:
            previous = _previous_artwork(root.parent, image_id, body, angles)
            if previous:
                artwork, folder, sheet, paint, sides = previous
                profiles = profiles or sides
                body = artwork['body']
                if face is None and artwork['face']:
                    face, face_source = artwork['face'], 'reused'
                if proportions is None:
                    proportions, proportion_source = artwork['proportions'], 'reused'
                expressions = expressions or paint
                context['artworkFrom'] = str(folder)
        body = body or saved.get('body', 'humanoid')
        context['body'] = body
        if 'outer' in context['views'] and (identity or body == 'compact'):
            raise ValueError('A separate outer layer needs a humanoid head and a full cutout sheet')
        if profiles and body != 'humanoid':
            raise ValueError('The four side views need a humanoid sheet')
        if saved.get('analysis') == project.sha256(result) and actor is None and selection is None:
            actor = saved.get('actor')
            if saved.get('selection'):
                selection = root/'renders'/saved['revision']/'selection.json'
        auto = None
        if not actor and not selection and len(tracks) > 1:
            auto = _foreground_track(report['frames'])
            context['foregroundTrack'] = auto[0] if auto else None
            if auto and auto[1] is None:
                actor = auto[0]
        if sheet:
            texture = project.import_reference(root, sheet, role='surface', origin='generated',
                                               references=sources, receipt='chat-outfit-v1' if identity else 'chat-cutouts-v1')
        elif matching_sheet and body == saved.get('body', 'humanoid'):
            texture = refs[saved['sheet']]
            if texture.get('references') != sources:
                texture = None
        else:
            texture = None
        if not texture:
            refs = project.SKILL_ROOT/'references'
            if identity:
                template = 'chat-outfit.md'
                context['characterSheet'] = str(root/identity['sheet'])
                context['profilePrompt'] = (refs/'chat-outfit-profiles.md').read_text('utf8')
                context['headFit'] = _head_fit(None, identity['proportions'][0], 'wardrobe')
                context['skeleton'] = dict(height=1000, chin=identity['proportions'][0], joints=identity['joints'])
            elif body == 'compact':
                template = 'chat-compact.md'
                context.update(_front_fit(context['image'], body, proportions, proportion_source))
            else:
                template = 'chat-sheet.md'
                if rig:
                    context['headFit'] = _head_fit(None, rig['chin'], 'sharedRig')
                    context['skeleton'] = dict(height=1000, chin=rig['chin'], joints=rig['joints'])
                else:
                    context.update(_front_fit(context['image'], body, proportions, proportion_source))
                context['profilePrompt'] = (refs/'chat-profiles.md').read_text('utf8')
            prompt = (refs/template).read_text('utf8')
            if any(k.startswith('detail-') for k in views):
                prompt += ('\nUse the extra references for the matching facial features, hair, clothing and '
                           'accessories. Follow the full-length views for scale, orientation and placement. '
                           'Draw each feature once, on the part that carries it.')
            if 'rearAttachment' in context:
                prompt += ('\nThe projecting rear accessory has its own mesh. Leave it out of every cutout, '
                           'including the hair and both garment views. Paint the uninterrupted fabric and hair '
                           'beneath it. Keep embroidered and printed motifs on the garment.')
            elif template == 'chat-sheet.md':
                prompt += '\nIf the reference has a tail, include it behind the dress in the third top cell.'
            if 'outer' in context['views']:
                prompt += ('\nThe supplied outer layer covers the hair. In the second top cell paint only '
                           'its continuous inner lining from crown to hem, following the outline of the '
                           'outer layer. The exterior comes directly from the separate rear texture.')
            return dict(status='needs_artwork', prompt=prompt, **context)
        context['sheet'] = str(root/texture['path'])
        if profiles:
            sides = project.import_reference(root, profiles, role='surface', origin='generated',
                                             references=(texture['id'],), receipt='chat-profiles-v1')
        else:
            sides = next((entry for entry in doc['references'] if entry['id'] == saved.get('profiles')
                          and entry.get('references') == [texture['id']] and body == 'humanoid'), None)
        context['profiles'] = str(root/sides['path']) if sides else None
        if identity:
            face, face_source = identity['face'], 'character'
        elif face is None and saved.get('sheet') == texture['id'] and body == saved.get('body') and saved.get('face'):
            face, face_source = saved['face'], 'saved'
        context.update(face=face, faceSource=face_source)
        if expressions:
            paint = project.import_reference(root, expressions, role='surface', origin='generated',
                                             references=(texture['id'],), receipt='chat-expressions-v1')
        else:
            paint = next((entry for entry in doc['references'] if entry['id'] == saved.get('paint')
                          and entry.get('references') == [texture['id']]), None)
        context['expressions'] = str(root/paint['path']) if paint else None
        if identity and identity.get('paint'):
            context['expressions'] = str(root/identity['paint'])
        if (proportion_source is None and saved.get('sheet') == texture['id']
                and saved.get('body', 'humanoid') == body
                and (saved.get('proportions') is not None or 'revision' in saved)):
            # Completed projects written before automatic fitting may have
            # used the old template defaults. Preserve their original rig.
            proportions = saved['proportions']
            proportion_source = saved.get('proportionsFallback') or 'saved'
        context.update(proportions=proportions, proportionsSource=proportion_source)
        prefs = dict(sheet=texture['id'], sourceViews=views, proportions=proportions, body=body, face=face,
                     paint=paint['id'] if paint else None, profiles=sides['id'] if sides else None)
        if identity:
            prefs['identity'] = identity
        if rig:
            prefs['rig'] = rig
        if not actor and not selection and not auto and len(tracks) > 1:
            project.write_json(settings, prefs)
            return dict(status='needs_subject_review', **context)
        mapping = json.loads(selection.read_bytes()) if selection else None
        if selection and not isinstance(mapping, dict):
            raise ValueError('Select a performer using a source-frame to observation-index object')
        receipt = render(root, result, context, actor, auto[1] if auto else mapping, identity, rig)
        prefs['face'] = receipt['face']
        prefs['eyeScale'] = receipt['eyeScale']
        prefs['proportions'] = receipt['proportions']
        if receipt['proportionsSource'] in ('sheet', 'template'):
            prefs['proportionsFallback'] = receipt['proportionsSource']
        project.write_json(settings, dict(**prefs, revision=receipt['revision'],
                           analysis=receipt['motion']['observationSha256'], actor=actor, selection=mapping is not None))
        return receipt


def render(root, observations, context, actor, mapping, identity=None, rig=None):
    from . import chat_review, face_landmarks, image_model, sheet_model
    from .vrm_reference_motion import build_motion
    from .vrm_fit_motion import fit_motion
    from .vrm_export import export_video, frame_count
    from .source_gestures import details

    library = root/'library'
    with TemporaryDirectory(dir=native(root, force=True)) as tmp:
        work = Path(plain(tmp))
        recipe, model = work/'parts.json', work/'outfit.vrm'
        raw, fitted = work/'dance.vrma', work/'fitted.vrma'
        compact = context['body'] == 'compact'
        layout = sheet_model.cutouts(context['sheet'], 2 if compact or identity else 4)
        standing = colours = None
        fit_source = context['proportionsSource']
        if fit_source is None:
            from .sheet_proportions import estimate
            values, source, standing, colours = estimate(context['image'], context['sheet'], layout, compact,
                                                character=identity and identity['proportions'], lined='outer' in context['views'])
            if rig:
                prior, hem, tip = values
                chin = rig['chin']
                values = [chin, *(round(chin+(v-prior)*(1.-chin)/(1.-prior), 3) for v in (hem, tip))]
            context.update(proportions=values, proportionsSource=source)
        elif not compact and not identity and not rig:
            from .sheet_proportions import standing_reference
            _, standing = standing_reference(context['image'])
        proportions = context['proportions'] or ()
        if compact:
            parts = sheet_model.register_compact(context['sheet'], recipe, *proportions, layout=layout)
        else:
            if identity:
                fit_source = 'wardrobe'
            elif rig:
                fit_source = 'sharedRig'
            context['headFit'] = _head_fit(standing, proportions[0] if proportions else .34, fit_source)
            sections = None
            if not identity and 'side' in context['views']:
                from .sheet_proportions import view_sections
                sections = view_sections(context['views'], proportions[0] if proportions else .34,
                                         colours=colours, source_chin=standing and standing['original'])
                if sections and 'hairTip' in sections:
                    proportions[2] = sections['hairTip']
                context['viewFit'] = 'measured' if sections else 'artwork'
            parts = sheet_model.register(context['sheet'], recipe, layout=layout, profiles=context['profiles'], standing=standing,
                                         outer=context['views'].get('outer'), region=context.get('outerRegion'),
                                         attachment=context.get('rearAttachment'), views=context['views'],
                                         identity=identity, workspace=root, sections=sections, rig=rig,
                                         **dict(zip(('chin','hem','hair'), proportions)))
        if rig and rig.get('portrait'):
            from .sheet_portrait import bind
            head = next(p for p in parts['parts'] if p['id']=='head')
            context = dict(context, face=bind(head, rig['portrait']), faceSource='character')
        if context['face'] is None:
            face = face_landmarks.locate(parts, compact)
            context = dict(context, face=face, faceSource='detected' if face else 'unresolved')
            if not face and context['expressions']:
                raise ValueError('Could not place the expression sheet. Measure --face on the front cutout')
        parts.update(splitDetails=True, eyeSockets=context['face'])
        project.write_json(recipe, parts)
        built = image_model.build(recipe, model)
        context['eyeScale'] = built['eyeScale']
        context['skeleton'] = dict(height=parts['heightPixels'],joints=parts['joints'])
        context['surfaces'] = {p['part']:p['surfaces'] for p in built['parts']}
        wrists = chat_review.WristReview()
        face_plane = None
        if not compact and context['face']:
            import numpy as np
            skull = next(p for p in parts['parts'] if p['id'] == 'head')
            x, y, w, h = skull['placement']
            left, top, right, bottom = skull['crop']
            scale = np.array([w/(right-left), h/(bottom-top)])
            lx, ly, rx, ry, _, mouth = context['face'][:6]
            center = np.array([(lx+rx)/2, (ly+ry)/2])
            offset = np.array([x, y])+center*scale-parts['joints']['head'][:2]
            units = 1.3/parts['heightPixels']
            face_plane = (np.r_[offset, 0.]*units, (rx-lx)*scale[0]*units, (mouth-center[1])*scale[1]*units)
        with details(context['video']) as measure:
            motion = build_motion(observations, model, raw, actor_track_id=actor, selection=mapping,
                                  broad_feet=True, weight_shift=True, on_pose=wrists.observe, measure=measure,
                                  face_plane=face_plane)
        models, actions = [('default', model)], [('dance','Motion',raw)]
        faces = {'default': context['face']} if context['face'] else None
        paint = {'default': context['expressions']} if context['expressions'] else None
        preview = work/'review'
        source = vrm_library.build(preview, models, actions, faces=faces, expressions=paint)
        has_arms = any(k.endswith(('Arm', 'Hand')) for k in motion['animationChannels'])
        # The coarse fitting grid can miss a cuff edge. Retry once using the
        # sides that intersected the head in actual playback, then review
        # every frame again. Only the selected fit leaves the workspace.
        contacts = ()
        for attempt in range(2):
            if has_arms:
                candidate = fitted if not attempt else work/'clearance.vrma'
                result = fit_motion(preview, source['revision'], 'default', 'dance', candidate,
                                    front_contact=True, wrist_levels=wrists.levels, head_contacts=contacts)
                bindings = [('default', 'dance', candidate)]
                draft = vrm_library.build(preview, models, actions, fits=bindings, faces=faces, expressions=paint)
            else:
                result = dict(fitSha256=motion['sha256'], durationSeconds=motion['durationSeconds'])
                bindings, draft = [], source
            duration = result['durationSeconds']
            clock = dict(outfit='default', action='dance', fps=60, frames=frame_count(duration, 60),
                         terminalSampleSeconds=duration)
            review = chat_review.inspect(Path(draft['path']), clock, face=context['face'], wrists=wrists)
            if attempt:
                improved = chat_review.improves_head_clearance(checks, review)
                history = dict(first=contacts, retry=review['dance']['armHeadIntersectionFrames'],
                               selected='retry' if improved else 'first')
                if not improved:
                    checks['headClearance'] = history
                    break
                review['headClearance'] = history
            fit, checks, selected = result, review, bindings
            contacts = checks['dance']['armHeadIntersectionFrames']
            if not has_arms or not any(contacts):
                break
        release = vrm_library.build(library, models, actions, fits=selected, faces=faces, expressions=paint)
        revision = release['revision']
        destination = root/'renders'/revision
        destination.mkdir(parents=True, exist_ok=True)
        recipe.replace(destination/'parts.json')
        if mapping is not None:
            project.write_json(destination/'selection.json', mapping)
    video = export_video(library, revision, 'default', 'dance', destination/'dance.webm')
    if context['face'] is None:
        checks.update(needsReview=True, faceReview='Check for a visible face and supply --face if present')
    if context['proportionsSource'] in ('sheet', 'template'):
        checks.update(needsReview=True, proportionsReview='Check the standing shape and supply --proportions')
    checks['renderNeedsReview'] = checks['needsReview']
    if motion['gestureCoverage']['softEyes']:
        checks.update(needsReview=True, eyeReview='Check eyelid timing where motion blur obscures the eyes')
    coverage = motion['directionCoverage']
    if coverage['firstReviewSeconds'] is not None:
        checks.update(needsReview=True, sourceReview=dict(firstReviewSeconds=coverage['firstReviewSeconds'],
                      heldFrames=motion['heldFrames'], longGaps=coverage['longGaps']))
        if 'trackedArms' in coverage:
            checks['sourceReview']['trackedArms'] = coverage['trackedArms']
    receipt = dict(status='rendered', library=str(library), revision=revision, output=video, checks=checks,
                   recipe=str(destination/'parts.json'), fitSha256=fit['fitSha256'],
                   motion={k:v for k,v in motion.items() if k != 'output'}, **context)
    project.write_json(destination/'render.json', receipt)
    return receipt
