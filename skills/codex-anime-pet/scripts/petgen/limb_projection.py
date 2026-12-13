"""Per-shot weak-perspective inference for visible limb segments."""
import numpy as np

from .rig import rotation_between


def projected_segments(frames, observations, source):
    """Measure in-frame segments of unambiguous actors and score both endpoints."""
    points = np.full((len(frames), len(source), len(source[0]), 2), np.nan)
    scores = np.zeros(points.shape[:-1])
    for index, (frame, person) in enumerate(zip(frames, observations)):
        if frame['detectionState'] != 'detected' or person.get('identityAmbiguous'):
            continue
        joints = {joint['name']: joint for joint in person['joints']}
        for side, chain in enumerate(source):
            for part, name in enumerate(chain):
                joint = joints.get(name)
                if joint and 0 <= joint['x'] < frame['width'] and 0 <= joint['y'] < frame['height']:
                    points[index, side, part] = joint['x'], joint['y']
                    scores[index, side, part] = joint['score']
    deltas = np.diff(points, axis=2)
    confidence = np.minimum(scores[:, :, 1:], scores[:, :, :-1])
    return deltas, confidence


def projected_anchors(angles, measure, scores, reference, times, threshold, *, track_weak=False):
    """Keep a weak direction only with two compatible neighbors in the same run."""
    floor = max(.28, threshold - .14)
    candidates = (measure >= .22 * reference) & (scores >= floor)
    eligible = candidates
    if track_weak:
        faint = (measure >= .3 * reference) & (scores >= max(.22, threshold - .22))
        eligible = candidates | faint
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    selected = []
    for index in np.flatnonzero(eligible):
        lo = np.searchsorted(times, times[index] - 112.)
        hi = np.searchsorted(times, times[index] + 112., side='right')
        before = lo + np.flatnonzero(candidates[lo:index])
        after = index + 1 + np.flatnonzero(candidates[index+1:hi])
        before_cos = directions[before] @ directions[index]
        after_cos = directions[after] @ directions[index]
        reliable = scores[index] >= threshold
        corroborated = candidates[index] and np.count_nonzero(np.r_[before_cos, after_cos] > .75) >= 2
        if track_weak and faint[index] and not reliable and not corroborated:
            # Very faint joints need a sustained track at a consistent scale and
            # bearing, with a stronger measurement in the same neighborhood.
            close = lo + np.flatnonzero(faint[lo:hi])
            ratio = measure[close] / measure[index]
            match = close[(directions[close] @ directions[index] > .95)
                          & (ratio >= 1/1.45) & (ratio <= 1.45)]
            corroborated = (len(match) >= 4 and times[match[-1]] - times[match[0]] >= 90.
                            and np.any(candidates[match]))
        # An isolated opposite direction between agreeing observations is
        # possible at a fully visible fast turn. Keep it where the segment
        # has enough projected length and all its joints are confident.
        ambiguous = False
        if len(before) and len(after):
            strong_before = before[scores[before] >= max(.60, threshold)]
            strong_after = after[scores[after] >= max(.60, threshold)]
            last = strong_before[-1] if len(strong_before) else before[-1]
            following = strong_after[0] if len(strong_after) else after[0]
            ambiguous = (directions[last] @ directions[following] > .68
                         and max(directions[last] @ directions[index], directions[following] @ directions[index]) < .25
                         and (measure[index] < .52 * reference
                              or scores[index] < .65))
        if (reliable or corroborated) and not ambiguous:
            selected.append(index)
    return selected


def calibrate_segment_lengths(deltas, confidence, shot_ids, *, minimum_score=.6,
                              quantile=.9, minimum_observations=12):
    """Estimate projected lengths at extension, pooled over homologous sides.

    Deltas are shaped [frame, side, segment, XY]. Confidence is the minimum
    usable endpoint score. An uncalibrated shot/segment keeps NaN so its
    original pose is retained when played back.
    """
    lengths = np.linalg.norm(deltas, axis=-1)
    anchors = np.isfinite(lengths) & (lengths > 0) & (confidence >= minimum_score)
    output = {}
    for shot in dict.fromkeys(shot_ids):
        frames = np.asarray(shot_ids) == shot
        reference = np.full(deltas.shape[2], np.nan)
        for segment in range(deltas.shape[2]):
            selected = lengths[frames, :, segment][anchors[frames, :, segment]]
            if len(selected) >= minimum_observations:
                reference[segment] = np.quantile(selected, quantile)
        output[shot] = reference
    return output


def weak_perspective_directions(deltas, confidence, shot_ids, calibration, *,
                                minimum_score=.45):
    """Lift observed source ratios to unit vectors in a positive-forward basis.

    Shortening establishes the depth magnitude under the camera model. The
    forward sign is an inference. No direction is returned for an unobserved
    or uncalibrated segment. Lengths longer than the estimate remain planar.
    """
    lengths = np.linalg.norm(deltas, axis=-1)
    references = np.asarray([calibration[shot] for shot in shot_ids])[:, None, :]
    usable = (np.isfinite(lengths) & (lengths > 0) & np.isfinite(references)
              & (references > 0) & (confidence >= minimum_score))
    denominator = np.maximum(lengths, references)
    projected = np.zeros_like(deltas, dtype=float)
    np.divide(deltas, denominator[..., None], where=usable[..., None], out=projected)
    normal = np.where(usable, np.sqrt(np.maximum(0., 1. - (projected * projected).sum(axis=-1))), 0.)
    return np.concatenate((projected, normal[..., None]), axis=-1), usable


def limit_inferred_elevation(directions, usable, shot_ids, times_ms, *, radians_per_second):
    """Limit inferred elevation on the existing clock, independently within each shot.

    Average the lower and upper rate envelopes, then taper toward the original
    planar pose at missing observations. Limb directions in the image plane
    stay fixed. The taper generates no depth for an unobserved frame.
    """
    angles = np.where(usable, np.arcsin(np.clip(directions[..., 2], 0., 1.)), 0.)
    lower, upper = angles.copy(), angles.copy()
    blackout = np.where(usable, np.inf, 0.)
    steps = np.diff(times_ms) * radians_per_second / 1000.
    cuts = np.asarray(shot_ids[1:]) != np.asarray(shot_ids[:-1])
    for first, second, increment in ((0, len(angles) - 1, 1), (len(angles) - 1, 0, -1)):
        for row in range(first, second, increment):
            next_row = row + increment
            edge = min(row, next_row)
            if cuts[edge]:
                continue
            step = steps[edge]
            lower[next_row] = np.minimum(lower[next_row], lower[row] + step)
            upper[next_row] = np.maximum(upper[next_row], upper[row] - step)
            blackout[next_row] = np.minimum(blackout[next_row], blackout[row] + step)
    elevation = np.minimum((lower + upper) * .5, blackout)
    planar = directions[..., :2]
    length = np.linalg.norm(planar, axis=-1)
    projected = np.zeros_like(planar)
    np.divide(planar * np.cos(elevation)[..., None], length[..., None],
              out=projected, where=usable[..., None])
    return np.concatenate((projected, np.sin(elevation)[..., None]), axis=-1)


def apply_limb_directions(world, offsets, parents, chains, directions, usable):
    """Aim each fitted parent with the smallest rotation from its existing pose.

    The caller runs standard FK on the returned local rotations. The initial
    shoulder position and the existing independent wrist orientation remain
    anchored. Other branches retain their original world rotations.
    """
    posed = world.copy()
    for side, chain in enumerate(chains):
        for segment, (parent, child) in enumerate(zip(chain, chain[1:])):
            if usable[side, segment]:
                original = world[parent] @ offsets[child]
                posed[parent] = rotation_between(original, directions[side, segment]) @ world[parent]
            elif segment:
                # An unobserved hinge keeps its original local angle.
                ancestor = parents[parent]
                posed[parent] = posed[ancestor] @ world[ancestor].T @ world[parent]
    local = posed.copy()
    children = parents >= 0
    local[children] = np.swapaxes(posed[parents[children]], 1, 2) @ posed[children]
    return local
