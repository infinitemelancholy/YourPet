"""Check the generated mesh in desktop-sized playback before offering installation."""
from statistics import median

from .project import SKILL_ROOT
from .vrm_export import nearest_sample
from .vrm_part_review import OPEN_PLAYER, _review_page


LIMB_TOLERANCE = 1e-5


class WristReview:
    """Compare the selected dancer's direct wrist observations to rendered poses."""

    def __init__(self):
        self.observations = []
        self.levels = []
        self.detector = []

    def observe(self, time, joints, threshold):
        visible = {k: v['y'] for k, v in joints.items() if v['score'] >= threshold}
        levels = [None, None]
        self.levels.append((time, levels))
        if 'left_eye' not in visible or 'right_eye' not in visible:
            return
        eye = (visible['left_eye'] + visible['right_eye']) / 2
        for i, side in enumerate(('left', 'right')):
            wrist = visible.get(side + '_wrist')
            shoulder = visible.get(side + '_shoulder', eye)
            if wrist is not None and shoulder > eye:
                previous = joints[side+'_wrist'].get('detector')
                if previous is None:
                    self.detector.append((time, i, wrist < eye))
                elif previous['score'] >= threshold:
                    self.detector.append((time, i, previous['y'] < eye))
                self.observations.append((time, i, wrist < eye))
                levels[i] = (eye-wrist) / (shoulder-eye)

    def compare(self, times, poses):
        result = self._compare(times, poses, self.observations)
        if self.detector != self.observations:
            result['beforeTracking'] = self._compare(times, poses, self.detector)
        return result

    @staticmethod
    def _compare(times, poses, observations):
        usable, raised, missed, extra = [[0, 0] for _ in range(4)]
        first = None
        for time, side, high in observations:
            j = nearest_sample(times, time)
            usable[side] += 1
            raised[side] += high
            if high != poses[j][side]:
                counts = missed if high else extra
                counts[side] += 1
                if first is None:
                    first = times[j]
        return dict(usable=usable, aboveEyes=raised, missed=missed, extra=extra,
                    firstReviewSeconds=first)


def improves_head_clearance(first, retry):
    """Accept fewer cuff contacts without trading one playback defect for another."""
    def counts(review):
        dance = review['dance']
        for key in sorted(dance):
            if key.endswith('Frames') or key in ('missingHands', 'below20Percent'):
                value = dance[key]
                yield from value if isinstance(value, list) else (value,)
        yield dance['maxLimbLengthChange'] > LIMB_TOLERANCE
        if 'wristReview' in review:
            wrist = review['wristReview']
            yield from wrist['missed']
            yield from wrist['extra']
            if 'beforeTracking' in wrist:
                yield from wrist['beforeTracking']['missed']
                yield from wrist['beforeTracking']['extra']

    # The two fits share the rig and reference observations. A hidden hand
    # on a turn may flag both for review even after the cuff clears the head.
    before = first['dance']['armHeadIntersectionFrames']
    after = retry['dance']['armHeadIntersectionFrames']
    return sum(after) < sum(before) and all(b <= a for a, b in zip(counts(first), counts(retry), strict=True))


def inspect(base, video, *, face=None, wrists=None):
    script = (SKILL_ROOT/'assets/audit/hand_visibility.js').read_text('utf-8')
    with _review_page(base) as page:
        page.evaluate(OPEN_PLAYER, video['outfit'])
        size = page.evaluate(script, face)
        clock, poses = [], []
        result = dict(size=size, needsReview=False)
        for mode, action, count, fps in [('idle', None, 300, 15),
                                         ('dance', video['action'], video['frames'], video['fps'])]:
            missing = [0, 0]
            small = [0, 0]
            forearms = []
            contact_keys = ('forearmCrossing', 'armHeadIntersection', 'armTorsoIntersection')
            contacts = {key: [0, 0] for key in contact_keys}
            first_contact = dict.fromkeys(contact_keys)
            overlaps = 0
            intersections = 0
            first_intersection = None
            surface_hits = {}
            first_surface = {}
            peak = 0.
            clipped = 0
            drift = 0.
            first = None
            for start in range(0, count, 24):
                times = [i/fps for i in range(start, min(start+24, count))]
                if action and start+len(times) == count:
                    times[-1] = video['terminalSampleSeconds']
                rows = page.evaluate('q=>reviewHands(q)', dict(action=action, start=start, times=times))
                for t, sample in zip(times, rows, strict=True):
                    left, right, mask_l, mask_r, edge, delta, overlap, hit, sleeves, *arm_contacts, surfaces, above = sample
                    for pair, touches in surfaces.items():
                        surface_hits[pair] = surface_hits.get(pair, 0) + touches
                        if touches:
                            first_surface.setdefault(pair, t)
                    if above is not None:
                        clock.append(t)
                        poses.append(above)
                    if hit:
                        intersections += 1
                        if first_intersection is None:
                            first_intersection = t
                    for key, (hit_l, hit_r) in zip(contact_keys, arm_contacts, strict=True):
                        contacts[key][0] += hit_l
                        contacts[key][1] += hit_r
                        if (hit_l or hit_r) and first_contact[key] is None:
                            first_contact[key] = t
                    if sleeves is not None:
                        forearms.append(sleeves)
                    for j, (visible, full) in enumerate(((left, mask_l), (right, mask_r))):
                        missing[j] += visible == 0
                        small[j] += visible < .2*full
                    clipped += edge
                    drift = max(drift, delta)
                    overlaps += overlap > .2
                    peak = max(peak, overlap)
                    if first is None and (edge or hit or overlaps or first_surface or any(missing) or any(small)
                                          or any(x is not None for x in first_contact.values()) or drift > LIMB_TOLERANCE):
                        first = t
            result[mode] = dict(samples=count, fps=fps, missingHands=missing, below20Percent=small,
                                footOverlapFrames=overlaps, maxFootBoxOverlap=peak,
                                footIntersectionFrames=intersections, firstFootIntersectionSeconds=first_intersection,
                                edgeFrames=clipped, maxLimbLengthChange=drift, firstReviewSeconds=first)
            for key, counts in contacts.items():
                result[mode][key+'Frames'] = counts
                result[mode]['first'+key[0].upper()+key[1:]+'Seconds'] = first_contact[key]
            for pair, count in surface_hits.items():
                result[mode][pair+'IntersectionFrames'] = count
                result[mode]['first'+pair[0].upper()+pair[1:]+'Seconds'] = first_surface.get(pair)
            if forearms:
                fractions = [median(side) for side in zip(*forearms)]
                result[mode]['medianForearmVisibility'] = fractions
                if min(fractions) < .2 and first is None:
                    first = next(i/fps for i, values in enumerate(forearms) if min(values) < .2)
                    result[mode]['firstReviewSeconds'] = first
            result['needsReview'] |= first is not None
        if wrists is not None and face is not None:
            if poses:
                result['wristReview'] = wrists.compare(clock, poses)
                result['needsReview'] |= result['wristReview']['firstReviewSeconds'] is not None
            else:
                result.update(needsReview=True, faceReview='Check the eye locations on the front texture')
    return result
