"""Local close-up measurements, matched to the selected person's eyes and wrists."""
from contextlib import ExitStack, contextmanager, closing

from .project import DATA_ROOT, sha256
from .source_depth import PoseDepth, import_estimator


MODELS = {
    'face_landmarker': '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff',
    'hand_landmarker': 'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1',
}
MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/{0}/{0}/float16/1/{0}.task'


def _palm(points, sign):
    import numpy as np

    # Image axes point right and down. The winding reverses between hands.
    along = points[9] - points[0]
    normal = np.cross(points[5]-points[0], points[17]-points[0])
    facing = sign * normal[2] / max(1.e-9, np.linalg.norm(normal))
    return dict(facing=facing, direction=along, landmarks=points)


@contextmanager
def details(video, root=DATA_ROOT):
    """Decode on demand, even for cached body detections. Never track across people or shots."""
    from .motion_reference import _iter_media

    paths = {k: root/'models'/'gestures'/(k+'.task') for k in MODELS}
    if not all(p.is_file() for p in paths.values()):
        yield None
        return
    for name, path in paths.items():
        if sha256(path) != MODELS[name]:
            raise ValueError(f'Unexpected gesture model digest for {name}')
    import cv2
    import numpy as np

    mp = import_estimator(root)
    vision = mp.tasks.vision
    with ExitStack() as stack:
        def options(name):
            return mp.tasks.BaseOptions(model_asset_path=str(paths[name]))

        face = stack.enter_context(vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(base_options=options('face_landmarker'), output_face_blendshapes=True)))
        hands = stack.enter_context(vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(base_options=options('hand_landmarker'),
                                         min_hand_detection_confidence=.38, min_hand_presence_confidence=.48)))
        frames = stack.enter_context(closing(_iter_media(video, None, None, None)))
        depth = PoseDepth.from_cache(root=root)
        if depth:
            stack.callback(depth.close)

        def measure(row, joints, threshold):
            frame = next(frames)
            while frame.index < row['index']:
                frame = next(frames)
            if frame.index != row['index'] or frame.source_frame_id != row['sourceFrameId']:
                raise ValueError('Gesture measurements do not match the source frame')
            result = {}
            if len(row['observations']) > 1:
                # Keep just the luminance needed to follow an arm through
                # overlap. The selected track consumes these frames in order.
                scale = min(1., 960./max(frame.rgb.shape[:2]))
                gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
                if scale < 1.:
                    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                result['overlapFrame'] = (gray, scale)
            if depth and any(joints.get(side+'_ankle', {}).get('score', 0.) >= threshold
                             for side in ('left', 'right')):
                body = {}
                depth.attach(frame.rgb, round(row['ptsMs']), [{'joints': [j.copy() for j in joints.values()]}],
                             shot_id=row['shotId'], body=body)
                if body:
                    result['body'] = body

            def crop(center, size):
                scale = 224./size
                x, y = 112. - center * scale
                pixels = cv2.warpAffine(frame.rgb, np.array([[scale, 0., x], [0., scale, y]]),
                                        (224, 224), borderMode=cv2.BORDER_REPLICATE)
                return mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels)

            def point(name):
                p = joints.get(name)
                if p and p['score'] >= threshold:
                    return np.array([p['x'], p['y']])

            left, right = point('left_eye'), point('right_eye')
            if left is not None and right is not None:
                span = np.linalg.norm(left-right)
                if span >= 11:
                    center = (left+right)*.5 + [0., .31*span]
                    facial = crop(center,span*5.)
                    pred = face.detect(facial)
                    if pred.face_landmarks:
                        pts = np.array([[p.x, p.y] for p in pred.face_landmarks[0]])
                        eyes = (pts[[263, 33]]-.5)*span*5. + center
                        if np.max(np.linalg.norm(eyes-[left, right], axis=1)) < .67*span:
                            result['face'] = {p.category_name: p.score for p in pred.face_blendshapes[0]}
                            # Check local focus at a fixed interocular scale.
                            # A moving, distant face can yield confident but
                            # spurious blinks even when the video itself is HD.
                            band = cv2.cvtColor(facial.numpy_view()[76:120,68:156],cv2.COLOR_RGB2GRAY)
                            edge = cv2.Laplacian(band,cv2.CV_32F).std()
                            result['face']['eyeDetail'] = float(edge/(band.std()+12.))
                            result['face']['lipGap'] = 2.4*np.linalg.norm(pts[13]-pts[14])/np.linalg.norm(pts[263]-pts[33])
                            for name, corners, lids in [('Left', (362,263), (386,374)), ('Right', (33,133), (159,145))]:
                                aperture = np.linalg.norm(pts[lids[0]]-pts[lids[1]])
                                result['face']['aperture'+name] = aperture/np.linalg.norm(pts[corners[0]]-pts[corners[1]])
            for side, sign in (('left', 1), ('right', -1)):
                wrist, base, knuckle = (point(side+'_'+k) for k in ('wrist', 'hand_0', 'hand_9'))
                if wrist is None or base is None or knuckle is None:
                    continue
                width = np.linalg.norm(knuckle-base)
                if width < 7:
                    continue
                pred = hands.detect(crop(knuckle, width*4.5))
                if not pred.hand_landmarks:
                    continue
                pts = np.array([[p.x, p.y] for p in pred.hand_landmarks[0]])
                observed = (pts[[0, 9]]-.5)*width*4.5 + knuckle
                # Reject a neighbouring hand or a crossed wrist inside the crop.
                if np.linalg.norm(observed[0]-wrist) > width or np.linalg.norm(observed[1]-knuckle) > .72*width:
                    continue
                world = np.array([[p.x, p.y, p.z] for p in pred.hand_world_landmarks[0]])
                result[side] = _palm(world, sign)
            return result

        yield measure
