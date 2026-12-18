"""Convert selected image observations to a standard VRM Animation."""
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.spatial.transform import Rotation

from .motion_reference import MAX_ROTATION_BRIDGE_MS, compile_observed_motion
from .project import sha256
from .vrm_library import parse_glb
from .vrm_gestures import EXPRESSIONS, PRESETS, apply_gestures


_BASIS = np.diag([1., -1., 1.])
_TORSO = {
    'hips': ('left_hip', 'right_hip'),
    'spine': 'vrma_spine',
    'chest': 'vrma_chest',
    'upperChest': 'vrma_upper_chest',
    'neck': ('left_shoulder', 'right_shoulder'),
    'head': 'nose',
}
_LIMBS = {
    'UpperArm': 'shoulder', 'LowerArm': 'elbow', 'Hand': 'wrist',
    'UpperLeg': 'hip', 'LowerLeg': 'knee', 'Foot': 'ankle', 'Toes': 'big_toe',
}


def _rest_rig(model):
    document = parse_glb(model, 'VRMC_vrm')
    bones = document['extensions']['VRMC_vrm']['humanoid']['humanBones']
    nodes = document['nodes']
    parents = {child: index for index, node in enumerate(nodes) for child in node.get('children', ())}
    node_names = {bone['node']: name for name, bone in bones.items()}
    names, offsets, rest, joint_parents = [], [], [], []

    def visit(index, parent, world):
        node = nodes[index]
        if 'matrix' in node:
            transform = np.asarray(node['matrix'], float).reshape(4, 4).T
        else:
            transform = np.eye(4)
            transform[:3, 3] = node.get('translation', [0., 0., 0.])
            transform[:3, :3] = (Rotation.from_quat(node.get('rotation', [0., 0., 0., 1.])).as_matrix()
                                * np.asarray(node.get('scale', [1., 1., 1.])))
        world = world @ transform
        if index in node_names:
            position = _BASIS @ world[:3, 3]
            names.append(node_names[index])
            offsets.append(position - rest[parent] if parent >= 0 else position)
            rest.append(position)
            joint_parents.append(parent)
            parent = len(names) - 1
        for child in node.get('children', ()):
            visit(child, parent, world)

    root = bones['hips']['node']
    while root in parents:
        root = parents[root]
    visit(root, -1, np.eye(4))
    if set(names) != set(bones) or names[0] != 'hips':
        raise ValueError('Expected a connected VRM humanoid hierarchy rooted at hips')
    rig = dict(joint_names=names, joint_rest=np.array(rest),
               joint_parents=np.array(joint_parents), joint_offsets=np.array(offsets))
    boxes = document.get('extras', {}).get('petgenFootBoxes')
    if boxes is not None:
        rig['foot_boxes'] = np.array(boxes, float)
        rig['foot_boxes'][:, 0, 1] *= -1
    return rig


def _prepare_row(row, index, image_size):
    person = row['observations'][index]
    if person.get('inferenceKind') != 'detected-person':
        raise ValueError(f"Explicit selection at {row['sourceFrameId']} needs a detected person")
    width, height = image_size
    joints = {
        joint['name']: (dict(joint) if 0 <= joint['x'] < width and 0 <= joint['y'] < height else {**joint, 'score': 0.})
        for joint in person['joints']
    }
    landmarks = ('left_hip', 'right_hip', 'left_shoulder', 'right_shoulder')
    if all(name in joints for name in landmarks):
        hip_left, hip_right, shoulder_left, shoulder_right = (joints[name] for name in landmarks)
        for name, fraction in (('spine', .32), ('chest', .62), ('upper_chest', .83)):
            virtual = f'vrma_{name}'
            point = {'name': virtual, 'score': min(joints[item]['score'] for item in landmarks)}
            for axis in ('x', 'y'):
                hip = (hip_left[axis] + hip_right[axis]) * .5
                shoulder = (shoulder_left[axis] + shoulder_right[axis]) * .5
                point[axis] = hip + fraction * (shoulder - hip)
            joints[virtual] = point
    return {**row, 'observations': [{**person, 'joints': list(joints.values())}]}, joints


def _write_vrma(output, rig, times, locals_, source, travel=None, expressions=None):
    names = rig['joint_names']
    parents = rig['joint_parents']
    nodes = [{'name': name, 'translation': (_BASIS @ offset).tolist()}
             for name, offset in zip(names, rig['joint_offsets'])]
    for child, parent in enumerate(parents):
        if parent >= 0:
            nodes[parent].setdefault('children', []).append(child)

    binary = bytearray()
    views, accessors = [], []

    def accessor(values, kind):
        data = np.asarray(values, dtype='<f4').tobytes()
        view = len(views)
        views.append(dict(buffer=0, byteOffset=len(binary), byteLength=len(data)))
        binary.extend(data)
        info = dict(bufferView=view, componentType=5126, count=len(values), type=kind)
        if kind == 'SCALAR':
            info.update(min=[float(values[0])], max=[float(values[-1])])
        accessors.append(info)
        return len(accessors) - 1

    clock = accessor(times, 'SCALAR')
    channels, samplers = [], []
    for joint, values in enumerate(locals_.transpose(1, 0, 2, 3)):
        if np.allclose(values, np.eye(3), atol=1e-7):
            continue
        rotations = Rotation.from_matrix(_BASIS @ values @ _BASIS).as_quat()
        flips = np.sum(rotations[1:] * rotations[:-1], axis=1) < 0
        rotations[1:] *= np.where(np.cumsum(flips) % 2, -1, 1)[:, None]
        channels.append(dict(sampler=len(samplers), target=dict(node=joint, path='rotation')))
        samplers.append(dict(input=clock, output=accessor(rotations, 'VEC4'), interpolation='LINEAR'))
    if travel is not None and np.any(travel):
        positions = (travel + rig['joint_rest'][0]) @ _BASIS
        channels.append(dict(sampler=len(samplers), target=dict(node=0, path='translation')))
        samplers.append(dict(input=clock, output=accessor(positions, 'VEC3'), interpolation='LINEAR'))
    preset, custom = {}, {}
    if expressions is not None:
        for name, weights in zip(EXPRESSIONS, expressions.T, strict=True):
            # VRMA stores expression weight in the x component of a translation.
            index = len(nodes)
            nodes.append(dict(name=name))
            tracks = preset if name in PRESETS else custom
            tracks[name] = dict(node=index)
            values = np.zeros((len(times), 3))
            values[:, 0] = weights
            channels.append(dict(sampler=len(samplers), target=dict(node=index, path='translation')))
            samplers.append(dict(input=clock, output=accessor(values, 'VEC3'), interpolation='LINEAR'))
    if not channels:
        raise ValueError('Selected observations did not produce any movement')

    extension = 'VRMC_vrm_animation'
    document = dict(
        asset=dict(version='2.0', generator='YourPet'),
        scene=0, scenes=[dict(nodes=[0])], nodes=nodes,
        extensionsUsed=[extension],
        extensions={extension: dict(specVersion='1.0', humanoid=dict(
            humanBones={name: dict(node=index) for index, name in enumerate(names)}))},
        animations=[dict(name='Reference motion', channels=channels, samplers=samplers)],
        buffers=[dict(byteLength=len(binary))], bufferViews=views, accessors=accessors,
        extras=dict(referenceMotion=source),
    )
    if preset:
        document['extensions'][extension]['expressions'] = dict(preset=preset, custom=custom)
        document['scenes'][0]['nodes'].extend(v['node'] for group in (preset, custom) for v in group.values())
    gltf = json.dumps(document, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    gltf += b' ' * (-len(gltf) % 4)
    with NamedTemporaryFile(dir=output.parent, suffix='.vrma', delete=False) as handle:
        candidate = Path(handle.name)
        try:
            handle.write(struct.pack('<4sII', b'glTF', 2, 28 + len(gltf) + len(binary)))
            handle.write(struct.pack('<I4s', len(gltf), b'JSON'))
            handle.write(gltf)
            handle.write(struct.pack('<I4s', len(binary), b'BIN\0'))
            handle.write(binary)
            handle.close()
            parse_glb(candidate, extension)
            candidate.replace(output)
        finally:
            candidate.unlink(missing_ok=True)
    return list(dict.fromkeys(nodes[row['target']['node']]['name'] for row in channels))


def _steady_directions(poses, timestamps, rig, arm_weights=None):
    """Filter planar directions in world coordinates without changing beat times."""
    from scipy.ndimage import median_filter
    parents = rig['joint_parents']
    world = np.arctan2(poses[:, :, 1, 0], poses[:, :, 0, 0])
    for i, parent in enumerate(parents):
        if parent >= 0:
            world[:, i] += world[:, parent]
    # Ignore isolated direction reversals at foreshortened elbows and wrists.
    x = median_filter(np.cos(world), size=(3, 1), mode='nearest')
    y = median_filter(np.sin(world), size=(3, 1), mode='nearest')
    angles = np.unwrap(np.arctan2(y, x), axis=0)
    # In a foreshortened arm the elbow can cross its shoulder in projection.
    # An unwrap then follows an implausible full revolution through the camera.
    # Resolve that ambiguity between nearby reliable endpoints on the original clock.
    window = np.searchsorted(timestamps, timestamps+210, side='right')-1
    for column, name in enumerate(rig['joint_names']):
        if not name.endswith(('UpperArm', 'LowerArm')):
            continue
        track = angles[:, column]
        for start, end in enumerate(window):
            arc = track[end] - track[start]
            if end <= start+1 or abs(arc) < 1.54*np.pi:
                continue
            track[end:] -= np.rint(arc/(2*np.pi)) * 2*np.pi
            track[start+1:end] = np.interp(timestamps[start+1:end], timestamps[[start, end]],
                                           track[[start, end]])
    filtered = np.empty_like(angles)
    if arm_weights is not None:
        arms = [i for i, name in enumerate(rig['joint_names']) if name.endswith('Arm')]
    for i, stamp in enumerate(timestamps):
        lo, hi = np.searchsorted(timestamps, [stamp-125, stamp+125])
        weights = np.exp(-.5*((timestamps[lo:hi]-stamp)/44.)**2)
        filtered[i] = np.average(angles[lo:hi], axis=0, weights=weights)
        if arm_weights is not None:
            local = weights[:, None] * arm_weights[lo:hi, arms]
            filtered[i, arms] = np.average(angles[lo:hi, arms], axis=0, weights=local)
    children = parents >= 0
    filtered[:, children] -= filtered[:, parents[children]]
    return Rotation.from_euler('z', filtered.ravel()).as_matrix().reshape(poses.shape)


def _orient_broad_feet(rotations, rig):
    """Interpret a lateral toe signal as toe-out rather than balancing on one edge."""
    from .vrm_footwear import broad_foot_axes
    names = rig['joint_names']
    for side in ('left', 'right'):
        foot = names.index(side+'Foot')
        parent = rig['joint_parents'][foot]
        basis = np.broadcast_to(np.eye(3), rotations[:, foot].shape)
        while parent >= 0:
            basis = rotations[:, parent] @ basis
            parent = rig['joint_parents'][parent]
        world = basis @ rotations[:, foot]
        rotations[:, foot] = basis.transpose(0, 2, 1) @ broad_foot_axes(world)


def _arm_support(rows, threshold):
    """Recover individual projected directions without raising landmark scores."""
    from .limb_projection import calibrate_segment_lengths, projected_anchors, projected_segments

    sides = ('left', 'right')
    bones = ('UpperArm', 'LowerArm', 'Hand')
    source = [[side + '_' + _LIMBS[name] for name in bones] for side in sides]
    actors = [row['observations'][0] for row in rows]
    times = np.asarray([row['ptsMs'] for row in rows], float)
    starts = [0]
    for i in range(1, len(rows)):
        if (rows[i].get('interpolationBreakBefore')
                or times[i] - times[i-1] > rows[i-1]['durationMs'] + 1e-6
                or actors[i].get('actorTrackId') != actors[i-1].get('actorTrackId')
                or actors[i].get('identityAmbiguous') or actors[i-1].get('identityAmbiguous')):
            starts.append(i)
    support = {}
    for lo, hi in zip(starts, starts[1:] + [len(rows)]):
        if hi - lo < 3:
            continue
        deltas, confidence = projected_segments(rows[lo:hi], actors[lo:hi], source)
        lengths = calibrate_segment_lengths(deltas, confidence, [0] * (hi-lo), minimum_score=threshold)[0]
        for side, segment in np.ndindex(deltas.shape[1:3]):
            reference = lengths[segment]
            if not np.isfinite(reference):
                continue
            vectors = deltas[:, side, segment]
            scores = confidence[:, side, segment]
            angles = np.arctan2(vectors[:, 1], vectors[:, 0])
            anchors = projected_anchors(angles, np.linalg.norm(vectors, axis=1), scores,
                                        reference, times[lo:hi], threshold, track_weak=True)
            pair = (sides[side] + bones[segment], sides[side] + bones[segment + 1])
            for index in anchors:
                if scores[index] < threshold:
                    support.setdefault(lo + index, set()).add(pair)
    return support


def _direction_coverage(frames, directions, start, bones, breaks):
    """Count source exposures before smoothing, contact fitting and resampling."""
    counts = {name: dict(direct=0, supported=0, interpolated=0, fallback=0) for name in bones}
    gaps = {}
    longest = {}
    first = None
    missing = set()
    for row in frames:
        time = row['ptsMs'] - start
        observed = directions.get(row['sourceFrameId'])
        if observed is None:
            gaps.clear()
            first = time if first is None else min(first, time)
            continue
        for name, summary in counts.items():
            state = observed.get(name, 'fallback')
            summary[state] += 1
            if state != 'fallback':
                gaps.pop(name, None)
                continue
            key = row['shotId']
            if name not in gaps or gaps[name][0] != key or row['sourceFrameId'] in breaks:
                gaps[name] = (key, time)
            begin = gaps[name][1]
            end = time + row['durationMs']
            if end - begin > longest.get(name, 0.):
                longest[name] = end - begin
                summary['longestFallbackSeconds'] = [begin / 1000., end / 1000.]
            if end - begin > MAX_ROTATION_BRIDGE_MS + 1e-6:
                missing.add(name)
                first = begin if first is None else min(first, begin)
    return dict(bones=counts, longGaps=sorted(missing),
                firstReviewSeconds=first / 1000. if first is not None else None)


def _tracked_torso(before, after):
    """A continuous torso can carry pose smoothing through weak limb estimates."""
    a, b = (row['observations'][0] for row in (before, after))
    if not (a.get('bbox') and b.get('bbox')):
        return False
    radius = .12*min(p['bbox'][3]-p['bbox'][1] for p in (a, b))
    landmarks = ('left_shoulder', 'right_shoulder', 'left_hip', 'right_hip')
    previous = {j['name']: j for j in a['joints'] if j['name'] in landmarks and j['score'] >= .3}
    pairs = [(previous[j['name']], j) for j in b['joints']
             if j['name'] in previous and j['score'] >= .3]
    return len(pairs) >= 2 and all(np.hypot(p['x']-q['x'], p['y']-q['y']) < radius for p, q in pairs)


def _clipped_edge(rows, threshold):
    """Find the first usable upper body as the actor crosses a frame edge."""
    required = {'nose', 'left_shoulder', 'right_shoulder', 'left_hip', 'right_hip',
                'left_elbow', 'right_elbow', 'left_ear', 'right_ear'}
    for i, row in enumerate(rows):
        if i:
            a, b = sorted((rows[i-1], row), key=lambda item: item['ptsMs'])
            if b.get('interpolationBreakBefore') or b['ptsMs'] - a['ptsMs'] > a['durationMs'] + 1e-6:
                break
        person = row['observations'][0]
        visible = {j['name'] for j in person['joints'] if j['score'] >= threshold}
        if required <= visible:
            return i
        if 'bbox' not in person:
            break
        x, y, right, bottom = person['bbox']
        if min(x, y, row['width']-right, row['height']-bottom) > 1:
            break
    return 0


def build_motion(observations, model, output, *, actor_track_id=None, selection=None,
                 score_threshold=.45, broad_feet=False, stabilize=False, weight_shift=False, on_pose=None,
                 measure=None, face_plane=None, outfit_models=()):
    """Retarget a numeric analyze-motion artifact; return source and coverage evidence.

    A review may specify {sourceFrameId: observationIndex}; null and absent
    entries hold the last resolved pose. The same rule applies to missing
    detections of an explicitly requested track. No actor is substituted.
    """
    observations, model, output = map(Path, (observations, model, output))
    outfit_models = tuple(map(Path, outfit_models))
    if any(output.resolve() == path.resolve() for path in (observations, model, *outfit_models)):
        raise ValueError('Animation output must be a different file from its inputs')
    if selection is not None and actor_track_id is not None:
        raise ValueError('Use either one actor track or a reviewed frame selection')
    report = json.loads(observations.read_bytes())
    frames = report.get('frames')
    if report.get('schema') != 'petgen-motion-reference-v1' or not frames:
        raise ValueError('Expected observations from analyze-motion')
    if selection is not None and set(selection) - {row['sourceFrameId'] for row in frames}:
        raise ValueError('Selection includes source frames outside the observations')
    rig = _rest_rig(model)
    if outfit_models:
        if not (weight_shift and broad_feet):
            raise ValueError('Shared shoe clearance requires --weight-shift and --broad-feet')
        from .vrm_footwear import shared_foot_boxes
        rig['foot_boxes'] = shared_foot_boxes([rig, *map(_rest_rig, outfit_models)])
    if face_plane is not None:
        rig['face_plane'] = face_plane
    joint_map = {**_TORSO, **{f'{side}{bone}': f'{side}_{landmark}'
                             for side in ('left', 'right') for bone, landmark in _LIMBS.items()}}
    joint_map = {key: value for key, value in joint_map.items() if key in rig['joint_names']}
    torso_chain = [name for name in _TORSO if name in joint_map]
    aim_children = dict(zip(torso_chain, torso_chain[1:]))
    fitted = Counter()
    tracks = Counter()
    first_pose = None
    solved = {}
    edge_holds = {}
    selected = {}
    detail_counts = Counter(face=0, eyeLine=0, softEyes=0, left3D=0, right3D=0, left2D=0, right2D=0)
    directions = {}
    source_breaks = set()
    start = float(frames[0]['ptsMs'])
    stabilize = stabilize or weight_shift
    from .source_arm_flow import SelectedArmFlow
    flow = SelectedArmFlow(reviewed_selection=selection is not None)
    for _, group in groupby(frames, key=lambda frame: frame['shotId']):
        chosen = []
        for row in group:
            frame_id = row['sourceFrameId']
            candidates = row['observations']
            if selection is not None:
                index = selection.get(frame_id)
                if index is None:
                    continue
                if type(index) is not int or not 0 <= index < len(candidates):
                    raise ValueError(f'Invalid selected observation index at {frame_id}')
            else:
                indices = [index for index, actor in enumerate(candidates)
                           if actor.get('inferenceKind') == 'detected-person'
                           and not actor.get('identityAmbiguous')
                           and (actor_track_id is None or actor.get('actorTrackId') == actor_track_id)]
                if not indices:
                    continue
                if len(indices) != 1 or (actor_track_id is None and len(candidates) != 1):
                    raise ValueError(f'Choose a person for source frame {frame_id}')
                index = indices[0]
                if actor_track_id is None and tracks and candidates[index].get('actorTrackId') not in tracks:
                    raise ValueError(f'Actor identity changed at {frame_id}; provide a reviewed selection')
            tracks[candidates[index].get('actorTrackId')] += 1
            prepared, joints = _prepare_row(row, index, (row['width'], row['height']))
            if measure is not None:
                prepared['details'] = measure(row, joints, score_threshold)
                flow.observe(prepared, joints, score_threshold)
            chosen.append(prepared)
            if weight_shift:
                selected[frame_id] = prepared

        if not chosen:
            continue
        for prepared in chosen:
            if weight_shift:
                for chain, points in prepared.get('details', {}).get('body', {}).items():
                    if chain in ('left', 'right'):
                        detail_counts[chain+'LegBody3D'] += 1
                        if len(points) == 3:
                            continue
                    detail_counts[chain+'Body3D'] += 1
            if on_pose is not None:
                joints = {p['name']: p for p in prepared['observations'][0]['joints']}
                on_pose((prepared['ptsMs']-start)/1000., joints, score_threshold)
        support = _arm_support(chosen, score_threshold) if weight_shift else {}
        motion = compile_observed_motion(chosen, rig, joint_map, observation_indices=[0] * len(chosen),
                                         score_threshold=score_threshold, sample_mode='source-continuous',
                                         aim_children=aim_children, direction_support=support)
        count = len(chosen)
        samples = motion['frames'][:count]
        poses = np.array([frame['localRotations'] for frame in samples])
        breaks = [bool(frame.get('interpolationBreakBefore')) for frame in samples]
        displacements = np.zeros((count, 3))
        expressions = np.zeros((count, len(EXPRESSIONS)))
        weights = np.ones(poses.shape[:2]) if support else None
        arm_weight = {'direct': 1., 'supported': .75}
        for i, evidence in enumerate(motion['observationEvidence']):
            if (weight_shift and selection is None
                    and evidence.get('interpolationBreakBefore') == 'uncertain-tracking'
                    and _tracked_torso(chosen[i-1], chosen[i])):
                breaks[i] = False
            fitted.update(evidence['fittedParentRotations'])
            states = dict.fromkeys(evidence['fittedParentRotations'], 'direct')
            states.update(dict.fromkeys(evidence.get('interpolatedParentRotations', ()), 'interpolated'))
            states.update(dict.fromkeys(evidence.get('supportedParentRotations', ()), 'supported'))
            for cue in evidence.get('sourceLimbConfidenceSupport', ()):
                states[cue['joint']] = 'supported'
            for side in chosen[i].get('trackedArms', ()):
                for name in (side+'UpperArm', side+'LowerArm'):
                    if states.get(name) == 'direct':
                        states[name] = 'supported'
            directions[evidence['sourceFrameId']] = states
            if weights is not None:
                # Avoid pulling a measured gesture toward a nearby stale pose.
                for j, name in enumerate(rig['joint_names']):
                    if name.endswith('Arm'):
                        weights[i, j] = arm_weight.get(states.get(name), .5)
        if stabilize:
            # A reviewed index sequence already resolves the subject on
            # ambiguous frames. Never smooth across an edit or a missing pose.
            stamps = np.array([row['ptsMs'] for row in chosen], float)
            if selection is not None:
                for i in range(1, count):
                    breaks[i] = (chosen[i].get('interpolationBreakBefore', False) or
                                 stamps[i]-stamps[i-1] > chosen[i-1]['durationMs'] + 1e-6)
            starts = [0] + [i for i in range(1, count) if breaks[i]]
            for lo, hi in zip(starts, starts[1:]+[count]):
                if hi-lo >= 3:
                    poses[lo:hi] = _steady_directions(poses[lo:hi], stamps[lo:hi], rig,
                                                     weights[lo:hi] if weights is not None else None)
                if weight_shift:
                    from .vrm_dance import articulate
                    displacements[lo:hi] = articulate(chosen[lo:hi], poses[lo:hi], rig, score_threshold,
                                                     broad_feet=broad_feet)
                    expressions[lo:hi] = apply_gestures(chosen[lo:hi], poses[lo:hi], rig, score_threshold,
                                                       detail_counts)
        # An actor crossing the edge of the frame can have only one
        # shoulder in view. Hold the nearest full pose within that shot
        # and keep the original exposure times and detection coverage.
        if selection is None and stabilize:
            for key, rows, end in (('entry', chosen, frames[0]), ('exit', chosen[::-1], frames[-1])):
                edge = rows[0]
                if edge['shotId'] != end['shotId'] or edge['sourceFrameId'] == end['sourceFrameId']:
                    continue
                extent = _clipped_edge(rows, score_threshold)
                if extent:
                    edge_holds[key] = extent
                    anchor = extent if key == 'entry' else -1-extent
                    span = slice(extent) if key == 'entry' else slice(-extent, None)
                    for values in (poses, displacements, expressions):
                        values[span] = values[anchor]
        if selection is None and chosen[0]['shotId'] == frames[0]['shotId']:
            first_pose = chosen[0]['sourceFrameId']
        for frame, pose, cut, shift, face in zip(samples, poses, breaks, displacements, expressions, strict=True):
            if cut:
                source_breaks.add(frame['sourceFrameId'])
            solved[frame['sourceFrameId']] = pose, cut, shift, face
    if not solved:
        raise ValueError('No selected detected-person observations')
    terminal = float(frames[-1]['ptsMs']) + float(frames[-1]['durationMs'])
    source_times = np.array([(float(row['ptsMs']) - start) / 1000 for row in frames] + [(terminal - start) / 1000])
    if not np.isfinite(source_times).all() or np.any(np.diff(source_times.astype(np.float32)) <= 0):
        raise ValueError('Source frame exposure times must strictly increase')
    # Pad an entrance from the same shot. Keep reviewed omissions and
    # earlier shots independent of the actor's first detected pose.
    if first_pose is not None:
        previous, _, shift, face = solved[first_pose]
    else:
        previous = np.broadcast_to(np.eye(3), (len(rig['joint_names']), 3, 3))
        shift, face = np.zeros(3), np.zeros(len(EXPRESSIONS))
    times, locals_, travel, faces = [], [], [], []
    last_shot, last_observed = None, False
    for time, row in zip(source_times, frames):
        match = solved.get(row['sourceFrameId'])
        if match is not None:
            if times and (match[1] or last_shot != row['shotId'] or not last_observed):
                times.append(time - min(.001, (time - times[-1]) * .5))
                locals_.append(previous)
                travel.append(shift)
                faces.append(face)
            previous, _, shift, face = match
        times.append(time)
        locals_.append(previous)
        travel.append(shift)
        faces.append(face)
        last_shot, last_observed = row['shotId'], match is not None
    times.append(source_times[-1])
    locals_.append(previous)
    travel.append(shift)
    faces.append(face)
    source = dict(sourceSha256=report.get('sourceSha256'), sourceFirstPtsMs=start, sourceEndPtsMs=terminal,
                  stabilized=stabilize, broadFeet=broad_feet, scoreThreshold=score_threshold,
                  sourceFrames=len(frames), observedFrames=len(solved), heldFrames=len(frames) - len(solved),
                  selectedActorFrames=dict(tracks), fittedParentFrames=dict(fitted))
    if edge_holds:
        source['clippedPoseHolds'] = edge_holds
    if outfit_models:
        source['clearanceModels'] = [sha256(path) for path in outfit_models]
    output.parent.mkdir(parents=True, exist_ok=True)
    samples = np.array(locals_)
    if broad_feet:
        _orient_broad_feet(samples, rig)
    if weight_shift:
        from .vrm_pivot import pivot_turns
        travel = np.array(travel)
        source['pivotTurns'] = pivot_turns(frames, selected, rig, np.array(times), samples, travel, score_threshold)
        source['weightShift'] = True
        source['gestureCoverage'] = dict(modelsAvailable=measure is not None, **detail_counts)
    animated = _write_vrma(output, rig, times, samples, source, travel if weight_shift else None,
                           np.array(faces) if detail_counts['face'] else None)
    bones = [name for name in joint_map if name.endswith(('Arm', 'Leg'))]
    coverage = _direction_coverage(frames, directions, start, bones, source_breaks)
    if flow.events:
        coverage['trackedArms'] = flow.events
        first = (min(event['startMs'] for event in flow.events)-start)/1000.
        if coverage['firstReviewSeconds'] is None or first < coverage['firstReviewSeconds']:
            coverage['firstReviewSeconds'] = first
    return dict(output=str(output), sha256=sha256(output), modelSha256=sha256(model),
                observationSha256=sha256(observations), durationSeconds=source_times[-1],
                animationChannels=animated, directionCoverage=coverage, **source)
