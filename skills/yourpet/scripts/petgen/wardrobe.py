"""Keep an authored character's rest pose and uncovered parts across outfits."""
import json

from . import project


def character(workspace):
    """Read a completed character once. Resolve art through its registered inputs."""
    root, doc = project.load_project(workspace)
    prefs = json.loads((root / 'chat.json').read_bytes())
    if (prefs.get('body') != 'humanoid' or not prefs.get('revision')
            or not prefs.get('face') or not prefs.get('proportions')):
        raise ValueError('Choose a rendered humanoid with reviewed proportions and face landmarks')
    if prefs.get('identity'):
        raise ValueError('Use the original character workspace as --outfit-of for every outfit')
    refs = {r['id']: r for r in doc['references']}
    sheet = refs[prefs['sheet']]
    base = json.loads((root / 'renders' / prefs['revision'] / 'parts.json').read_bytes())
    return dict(revision=prefs['revision'], face=prefs['face'], proportions=prefs['proportions'],
                eyeScale=prefs.get('eyeScale'),
                joints=base['joints'], imageSize=base['imageSize'],
                parts=[p for p in base['parts'] if p['id'] in ('head', 'hair', 'leftPalm', 'rightPalm')],
                sources=[root / refs[key]['path'] for key in sheet['references']], sheet=root / sheet['path'],
                profiles=root / refs[prefs['profiles']]['path'] if prefs.get('profiles') else None,
                paint=root / refs[prefs['paint']]['path'] if prefs.get('paint') else None)


def rig_template(workspace):
    """Keep a rest-space face and hand rig while the new look supplies its own headwear."""
    base = character(workspace)
    head = next(p for p in base['parts'] if p['id']=='head')
    portrait = head.get('portrait') or dict(png=str(base['sheet']), crop=head['crop'],
        placement=head['placement'], face=base['face'], scale=base['eyeScale'])
    return dict(revision=base['revision'], chin=base['proportions'][0], joints=base['joints'], portrait=portrait,
                hands={p['id']:p['handForm'] for p in base['parts'] if 'handForm' in p})


def freeze(root, base):
    """Import the shared art so removing an old project cannot break a new outfit."""
    copies = {path: project.import_reference(root, path, role='source') for path in base['sources']}
    sources = [item['id'] for item in copies.values()]
    sheet = project.import_reference(root, base['sheet'], role='surface', origin='generated',
                                     receipt='chat-cutouts-v1', references=sources)
    inputs = {'sheet': sheet['path']}
    for key, receipt in [('profiles', 'chat-profiles-v1'), ('paint', 'chat-expressions-v1')]:
        if base[key]:
            item = project.import_reference(root, base[key], role='surface', origin='generated',
                                            receipt=receipt, references=[sheet['id']])
            inputs[key] = item['path']
    parts = [{k: v for k, v in p.items() if k not in ('png', 'sidePng')} for p in base['parts']]
    for part in parts:
        if 'outerPng' in part:
            from pathlib import Path
            part['outerPng'] = copies[Path(part['outerPng'])]['path']
    return dict(revision=base['revision'], face=base['face'], proportions=base['proportions'],
                joints=base['joints'], imageSize=base['imageSize'], parts=parts, **inputs)


def shared_parts(root, identity):
    return {p['id']: dict(p, png=str(root / identity['sheet']),
                          **({'outerPng': str(root / p['outerPng'])} if 'outerPng' in p else {}),
                          **({'sidePng': str(root / identity['profiles'])} if 'sideCrop' in p else {}))
            for p in identity['parts']}
