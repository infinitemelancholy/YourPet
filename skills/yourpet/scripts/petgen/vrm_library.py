"""Build and activate local VRM outfits and a shared VRM Animation catalogue."""
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
from tempfile import TemporaryDirectory
from uuid import uuid4

from .project import SKILL_ROOT, sha256
from .project_lock import project_write_lock
from .local_preview import _watch_status_io
from .windows_paths import copyfile, native, read_text, rename, resolve

ID = re.compile(r'[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}')
REVISION = re.compile(r'vrm-[0-9a-f]{24}')


def parse_glb(path, extension):
    path = Path(native(path))
    with path.open('rb') as handle:
        header = handle.read(20)
        if len(header) != 20:
            raise ValueError(f'Incomplete model or motion: {path.name}')
        magic, version, size, length, kind = struct.unpack('<4sIII4s', header)
        if (magic != b'glTF' or version != 2 or kind != b'JSON' or
                size != path.stat().st_size or length > size - 20):
            raise ValueError(f'Expected a glTF 2 binary: {path.name}')
        document = json.loads(handle.read(length))
    info = document.get('extensions', {}).get(extension, {})
    if info.get('specVersion') != '1.0':
        raise ValueError(f'{path.name} requires {extension} 1.0')
    if any('uri' in item and not item['uri'].startswith('data:')
           for key in ('buffers', 'images') for item in document.get(key, [])):
        raise ValueError('Embed referenced textures and buffers before importing the asset')
    if extension == 'VRMC_vrm_animation' and not document.get('animations'):
        raise ValueError('The motion contains no animation')
    return document


def revision_for(manifest):
    data = {key: value for key, value in manifest.items() if key != 'revision'}
    canonical = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    return 'vrm-' + hashlib.sha256(canonical).hexdigest()[:24]


def release(library, revision):
    if not isinstance(revision, str) or not REVISION.fullmatch(revision):
        raise ValueError('Invalid VRM revision')
    base = library / 'releases' / revision
    manifest = json.loads(read_text(base / 'manifest.json'))
    if manifest.get('revision') != revision or revision_for(manifest) != revision:
        raise ValueError('The VRM manifest does not match its revision')
    return base, manifest


def referenced_assets(manifest):
    for outfit in manifest['outfits'].values():
        yield outfit['model']
        if 'expressions' in outfit:
            yield outfit['expressions']
    for action in manifest['actions'].values():
        yield action['motion']
        yield from action.get('fits', {}).values()
        yield from action.get('sources', {}).values()


def verify(library, revision):
    base, manifest = release(library, revision)
    listed = {a['url']: a['sha256'] for a in referenced_assets(manifest)}
    listed.update(manifest['player'])
    root = resolve(base)
    for relative, expected in listed.items():
        path = resolve(base / relative)
        if not path.is_relative_to(root) or sha256(path) != expected:
            raise ValueError(f'VRM package resource changed: {relative}')
    return base, manifest


def motion_for(action, outfit):
    return action.get('fits', {}).get(outfit, action['motion'])


def freeze_asset(stage, path, suffix, extension):
    # The validation and digest refer to the same immutable input snapshot.
    frozen = stage / 'assets-input' / 'incoming'
    copyfile(path, frozen)
    document = parse_glb(frozen, extension)
    digest = sha256(frozen)
    relative = 'assets-input/' + digest + suffix
    frozen.replace(stage / relative)
    return dict(url=relative, sha256=digest), document


def group_outfits(outfits, assignments):
    pets = {}
    owned = set()
    for pet, name, outfit, label in assignments:
        if not ID.fullmatch(pet) or not name.strip() or not label.strip():
            raise ValueError('Expected a pet ID, pet name, outfit ID and outfit name')
        if outfit not in outfits or outfit in owned:
            raise ValueError(f'Unknown or already assigned outfit: {outfit}')
        entry = pets.setdefault(pet, dict(id=pet, label=name.strip(), outfits=[]))
        if entry['label'] != name.strip():
            raise ValueError(f'Conflicting names for pet: {pet}')
        entry['outfits'].append(outfit)
        outfits[outfit]['label'] = label.strip()
        owned.add(outfit)
    if owned != outfits.keys():
        raise ValueError('Assign every outfit to exactly one pet')
    return list(pets.values())


def reference_key(document):
    """Two independently retargeted clips must have the same video, performer and clock."""
    ref = document.get('extras', {}).get('referenceMotion', {})
    actors = ref.get('selectedActorFrames', {})
    digest = ref.get('sourceSha256')
    if (not digest or len(actors) != 1 or not ref.get('sourceFrames') or
            next(iter(actors.values())) != ref['sourceFrames']):
        return None
    return digest, next(iter(actors)), ref.get('sourceFirstPtsMs'), ref.get('sourceEndPtsMs'), ref['sourceFrames']


def build(library, models, actions, dist=None, fits=(), faces=None, expressions=None, pets=(), sources=()):
    dist = Path(dist or SKILL_ROOT / 'assets/vrm-player/dist')
    if not (dist / 'index.html').is_file() or not (dist / 'host.js').is_file():
        raise ValueError('Build the VRM player with npm ci and npm run build in assets/vrm-player')
    library = resolve(library)
    parent = library / 'releases'
    Path(native(parent)).mkdir(parents=True, exist_ok=True)
    # Digest filenames can cross MAX_PATH even when their staging directory is short.
    # Keep filesystem operations (including temporary cleanup) in the native namespace.
    with project_write_lock(library), TemporaryDirectory(dir=native(library, force=True)) as temp:
        stage = Path(temp) / 'release'
        shutil.copytree(dist, stage)
        player = {p.relative_to(stage).as_posix(): sha256(p) for p in stage.rglob('*') if p.is_file()}
        (stage / 'assets-input').mkdir()
        manifest = dict(version=1, outfits={}, actions={}, player=player)
        for group, rows, key, suffix, extension in (
            ('outfits', models, 'model', '.vrm', 'VRMC_vrm'),
            ('actions', actions, 'motion', '.vrma', 'VRMC_vrm_animation'),
        ):
            for row in rows:
                name, path = row[0], Path(row[-1])
                if not ID.fullmatch(name) or name in manifest[group]:
                    raise ValueError(f'Invalid or duplicate {group} ID: {name}')
                ref, _ = freeze_asset(stage, path, suffix, extension)
                entry = {key: ref}
                if group == 'actions':
                    entry['label'] = row[1]
                manifest[group][name] = entry
        if pets:
            manifest['pets'] = group_outfits(manifest['outfits'], pets)
        for outfit, landmarks in (faces or {}).items():
            if outfit not in manifest['outfits']:
                raise ValueError(f'Unknown face outfit: {outfit}')
            manifest['outfits'][outfit]['face'] = landmarks
        for outfit, sheet in (expressions or {}).items():
            from PIL import Image
            if outfit not in (faces or {}):
                raise ValueError('An expression sheet needs the matching face landmarks')
            frozen = stage/'assets-input'/'incoming'
            copyfile(sheet, frozen)
            with Image.open(frozen) as image:
                if image.format != 'PNG' or image.width*2 != image.height*3:
                    raise ValueError('Expected three by two square expression tiles in a PNG')
                image.verify()
            digest = sha256(frozen)
            relative = 'assets-input/' + digest + '.png'
            frozen.replace(stage/relative)
            manifest['outfits'][outfit]['expressions'] = dict(url=relative, sha256=digest)
        for outfit, action_id, path in sources:
            if outfit not in manifest['outfits'] or action_id not in manifest['actions']:
                raise ValueError(f'Unknown source outfit or action: {outfit}/{action_id}')
            action = manifest['actions'][action_id]
            variants = action.setdefault('sources', {})
            if outfit in variants:
                raise ValueError(f'Duplicate motion source for {outfit}/{action_id}')
            extension = 'VRMC_vrm_animation'
            ref, doc = freeze_asset(stage, path, '.vrma', extension)
            identity = reference_key(doc)
            if not identity or identity != reference_key(parse_glb(stage/action['motion']['url'], extension)):
                raise ValueError(f'Motion source has a different performer, video or clock: {outfit}/{action_id}')
            variants[outfit] = ref
        for outfit, action_id, path in fits:
            if outfit not in manifest['outfits'] or action_id not in manifest['actions']:
                raise ValueError(f'Unknown fitted outfit or action: {outfit}/{action_id}')
            action = manifest['actions'][action_id]
            bound = action.setdefault('fits', {})
            if outfit in bound:
                raise ValueError(f'Duplicate motion fit for {outfit}/{action_id}')
            ref, doc = freeze_asset(stage, path, '.vrma', 'VRMC_vrm_animation')
            basis = doc.get('extras', {}).get('petgenMotionFit', {})
            source = action.get('sources', {}).get(outfit, action['motion'])
            if (basis.get('sourceSha256') != source['sha256'] or
                    basis.get('modelSha256') != manifest['outfits'][outfit]['model']['sha256']):
                raise ValueError(f'Motion fit was built for a different model or source clip: {outfit}/{action_id}')
            bound[outfit] = ref
            if 'petgenMotionExtent' in doc['extras']:
                sweep = doc['extras']['petgenMotionExtent']
                if (not isinstance(sweep, list) or len(sweep) != 2 or
                        not all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in sweep)):
                    raise ValueError(f'Invalid fitted motion extent for {outfit}/{action_id}')
                entry = manifest['outfits'][outfit]
                previous = entry.get('motionExtent', [0., 0.])
                entry['motionExtent'] = list(map(max, previous, sweep))
        for action in manifest['actions'].values():
            for outfit, source in action.get('sources', {}).items():
                # The player can retarget a plain source without an offline hand fit.
                action.setdefault('fits', {}).setdefault(outfit, source)
        revision = revision_for(manifest)
        manifest['revision'] = revision
        (stage / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf8')
        if not Path(native(parent / revision)).exists():
            rename(stage, parent / revision)
        base, _ = verify(library, revision)
    return dict(revision=revision, path=str(base))


def collect(library, packages, *, dist=None):
    """Combine single-pet releases without editing the sources or their active pointers."""
    models, assignments, fits, sources = [], [], [], []
    faces, sheets, actions = {}, {}, {}
    pet_ids, action_ids, labels = set(), set(), set()
    originals = {}
    for pet, name, source, revision in packages:
        if pet in pet_ids:
            raise ValueError(f'Duplicate pet ID: {pet}')
        pet_ids.add(pet)
        root, manifest = verify(Path(source), revision)
        if len(manifest.get('pets', [])) > 1:
            raise ValueError('Collect single-pet releases only')
        keys = {}
        for key, outfit in manifest['outfits'].items():
            # Preserve short readable keys, including when both projects use "default".
            slot = f'{pet}.{key}'
            if len(slot) > 80:
                slot = 'slot-' + hashlib.sha256(slot.encode()).hexdigest()
            keys[key] = slot
            models.append((slot, root / outfit['model']['url']))
            title = outfit.get('label') or ('默认装' if key == 'default' else key)
            assignments.append((pet, name, slot, title))
            if 'face' in outfit:
                faces[slot] = outfit['face']
            if 'expressions' in outfit:
                sheets[slot] = root / outfit['expressions']['url']
        for key, action in manifest['actions'].items():
            motion = action['motion']
            digest = motion['sha256']
            raw = root / motion['url']
            identity = reference_key(parse_glb(raw, 'VRMC_vrm_animation')) or digest
            if identity not in actions:
                action_id = key if key not in action_ids else 'motion-' + digest
                label = action['label']
                if label in labels:
                    label = f'{label} · {name}'
                    if label in labels:
                        label += f' ({action_id})'
                action_ids.add(action_id)
                labels.add(label)
                actions[identity] = action_id, label, raw
                originals[identity] = digest
            action_id = actions[identity][0]
            for outfit, slot in keys.items():
                source_ref = action.get('sources', {}).get(outfit, motion)
                if source_ref['sha256'] != originals[identity]:
                    sources.append((slot, action_id, root / source_ref['url']))
                fit = action.get('fits', {}).get(outfit)
                if fit and fit != source_ref:
                    fits.append((slot, action_id, root / fit['url']))
    return build(library, models, actions.values(), dist=dist, fits=fits,
                 faces=faces, expressions=sheets, pets=assignments, sources=sources)


def select(library, revision=None):
    library = Path(library).resolve()
    pointer = library / 'active.json'
    with project_write_lock(library):
        state = json.loads(pointer.read_bytes()) if pointer.is_file() else {}
        target = revision or state.get('previous')
        if not target:
            raise ValueError('No previous VRM revision')
        verify(library, target)
        if target != state.get('revision'):
            state = dict(revision=target, previous=state.get('revision'))
            pending = library / (uuid4().hex + '.tmp')
            try:
                pending.write_text(json.dumps(state), encoding='utf8')
                _watch_status_io(pending.replace, pointer)
            finally:
                pending.unlink(missing_ok=True)
    return state


def preview(library, revision, port):
    from .local_preview import preview_server
    base, _ = verify(Path(library).resolve(), revision)
    with preview_server(base, port) as server:
        print(f'http://127.0.0.1:{server.server_port}/index.html?manifest=manifest.json', flush=True)
        server.serve_forever()


def window(library, revision, outfit, size):
    from .local_preview import preview_server
    import subprocess
    import sys
    from threading import Thread
    from urllib.parse import urlencode
    if sys.platform != 'win32':
        raise ValueError('The standalone WebView2 window requires Windows x64')
    library = Path(library).resolve()
    if revision is None:
        revision = json.loads((library/'active.json').read_bytes())['revision']
    base, manifest = verify(library, revision)
    params = {'manifest':'manifest.json','embedded':'1'}
    if outfit:
        if outfit not in manifest['outfits']:
            raise ValueError(f'Unknown outfit: {outfit}')
        params['outfit'] = outfit
    with preview_server(base, 0) as server:
        serving = Thread(target=server.serve_forever,daemon=True)
        serving.start()
        try:
            url = f'http://127.0.0.1:{server.server_port}/index.html?'+urlencode(params)
            entry = SKILL_ROOT/'assets/webview2-host/launch.ps1'
            result = subprocess.run(['powershell.exe','-NoProfile','-STA','-File',str(entry),
                                     '-Url',url,'-Width',str(size[0]),'-Height',str(size[1])])
            if result.returncode:
                raise RuntimeError(f'The WebView2 host exited with code {result.returncode}')
        finally:
            server.shutdown()
            serving.join()
    return dict(revision=revision,closed=True)
