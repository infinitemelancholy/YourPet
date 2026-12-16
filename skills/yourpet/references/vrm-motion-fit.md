# Fitting an action to one outfit

One action ID and source VRMA can drive every outfit. A short arm or a bulky sleeve may need a different reach near the face. The experimental fitting command writes arm corrections into an ordinary VRMA during authoring. The preview, native host, standalone window and frame exporter play that file with the shared player.

The shared player calls upstream `createVRMAnimationClip` to map humanoid rotation tracks and scale hip translation. The fitting worker uses that same mapping when measuring the pose. [three-vrm motion retargeting](https://github.com/pixiv/three-vrm/blob/dev/packages/three-vrm-animation/src/createVRMAnimationClip.ts)

From the installed skill, run `python scripts/pet.py vrm-setup` with Node.js 22.12 or later available. It builds the player and offline fitter using their bundled npm lockfiles. Start with a frozen revision containing the raw action and the exact model to fit.

```sh
python scripts/pet.py vrm-fit-motion --library pets --revision vrm-REVISION --outfit winter --action dance --output winter-dance.vrma
python scripts/pet.py vrm-build --library pets --model winter winter.vrm --action dance Dance dance.vrma --fit winter dance winter-dance.vrma
```

The normal command fits contact and selects a continuous arm trajectory. To reuse a previously computed contact pass for the same inputs, supply `--first-pass previous.vrma`. The authoring report records source and model SHA-256, duration, sample counts and adjusted arm channels. The original hips, head and other motion curves remain in the file. Preview the exported motion closely at hand-to-face and hand-to-body contacts and through the surrounding frames. Review the hand shape and the original action's intended contact before activating the revision.

Each `--fit` accepts one outfit, action and candidate file. The build checks both input hashes in the candidate against the current model and source clip. Other outfits use the shared source clip unless they have their own fit. The live player snapshot exposes `sourceMotionSha256` for that source and `motionSha256` for the file it actually loaded. Use the version from `vrm-build` with the normal activation and rollback commands.

## Body, hand and face measurements

Run `python scripts/setup_models.py --core --dwpose --gestures --pose-depth` before `from-chat`. The generator matches face and hand crops to the selected person's eyes and wrists. It checks the original frame identifiers even when the body observations come from the local cache. It smooths each shot separately and writes bone rotations and expression curves to the action file.

`motion.gestureCoverage` counts original video frames before interpolation to 60 fps. Left and right refer to the performer. A single frame can contribute to several columns.

| Field | Meaning |
| --- | --- |
| `modelsAvailable` | The hand and face models were available for this analysis. Check the individual counts for detections. |
| `face` | A matched face supplied eyelid, mouth, brow and gaze measurements. |
| `eyeLine` | Both eyes supported a head tilt estimate. |
| `torsoBody3D` | A matching body supplied estimates of both hips and shoulders. |
| `leftArmBody3D`, `rightArmBody3D` | The shoulder, elbow and wrist were visible together. |
| `leftLegBody3D`, `rightLegBody3D` | The hip, knee and ankle supplied a measured leg bend. This includes frames with a visible heel and toe. |
| `leftBody3D`, `rightBody3D` | The hip, knee, ankle, heel and toe were visible together. |
| `left3D`, `right3D` | Hand landmarks supplied a palm normal. |
| `left2D`, `right2D` | Projected knuckles supplied a fallback orientation. |
| `leftFingers3D`, `rightFingers3D` | The hand supplied 21 landmarks for joint bends and finger spread. |
| `leftFingers2D`, `rightFingers2D` | The projected fingers supplied visible bends and spread. Depth remains unknown. |

Single-camera depth is an estimate. The solver fits the torso, scales bent arms to the character and estimates a hinge plane for each knee. During a run the heel can disappear behind the calf. The knee keeps its measured bend while the shoe orientation follows the available heel and toe measurements.

The solver bridges gaps of up to 100 ms between measurements in the same shot, separately for the torso, legs and shoes. Longer gaps and missing ends fade toward the projected pose. Coverage counts only measured chains. Check the ankle path through crossed steps and high lifts.

For a supported turn, `motion.pivotTurns` records the interval, support foot, angle and number of rear-view cues. The solver interpolates body poses between the two frontal stances. Check those intervals against the original footage, especially when the performer's back hides the limbs.

For jumps, include the ground before takeoff and after landing. The solver compares the lower of the two visible forefeet against nearby planted positions and checks whether the hips rise with them. It uses the model's shoe bounds to position the soles during a crouch. A moving camera or hidden toes can make the height unreliable.

Inspect the frames before, during and after a turn. The projected sides can be ambiguous when fingers overlap. The humanoid solver uses the character's arm lengths and face proportions when aiming near the mouth and forehead. Compare the fingertips as well as the wrist height. For a face-only clip, check that the unobserved arms stay relaxed.

## Cropped dance shots

When the source omits an ankle for a whole shot, a visible thigh can still aim the untracked shin inward. For a generated rig with measured shoe bounds, the chat workflow separates the projected shoe boxes by rotating the legs while keeping foot orientation. The same check applies to one- and two-frame fragments. Without the reference points needed for balance, the solver adds no root travel or inferred crossing. Inspect the original video to distinguish an unobserved step from a measured one.

## Resting arms

For an upright T-pose, the player keeps the wrist near the hip in profile by moving the upper arm slightly back and softening the elbow. The palm turns partway toward the thigh. The amount depends on the shoulder sockets relative to reach. A round body with forward sockets keeps the arms wrapped around the belly. For humanoid cutouts the template checks the garment at cuff height. When both sides flare beyond a hanging sleeve, it moves both arm sockets and their painted layers forward by at most four additional percent of reach. A one-sided attachment does not count as skirt width. The same rest rotations drive the gallery card. Authored clips supply their own joint rotations.

For a cape that widens above a narrow cuff, the cutout mesh also measures both sides along the resting forearm. Where the fabric reaches the arm, the outer panel rolls toward the back with a gradual transition at the elbow and wrist. This preserves the front silhouette and leaves the skeleton in place. The side view still needs inspection. The segment and triangle checks draw on the [three.js capsule example](https://github.com/mrdoob/three.js/blob/dev/examples/jsm/math/Octree.js).

Review the silhouette from the front, in profile and during a full turn. Check that the cuff clears the back of the garment when the elbow swings back. The implementation uses [three.js quaternion alignment](https://github.com/mrdoob/three.js/blob/dev/src/math/Quaternion.js) and [three-vrm rest transforms](https://github.com/pixiv/three-vrm/blob/dev/packages/three-vrm-core/src/humanoid/VRMRig.ts).

## Front panels and sleeves

A visible hand can emerge through a stationary coat. For [registered front panels](vrm-image-model.md), the builder stores a torso scale and six widths along each forearm in the model's `petgenSleeveFit` extras. The chat templates measure these from the cutouts automatically.

When a single cutout includes the shirt and hem, the builder sets `torsoContour`. At each sampled pose the fitter measures the skinned torso from the front and sides at different heights. It allows space for the sleeve at each point along the forearm, including the top and bottom of a tilted cuff. Separately registered panels and older models retain their measured radius up to the shoulder, so a short cape keeps room for the upper arm. Rebuild older cutout models to use the contour.

On cutout models with a separate head, the fitter also measures the posed front of the head along directions facing forward, sideways and down. This lets a raised cuff clear the chin and cheek. The solver steers the arm back toward the projected gesture during contact and preserves both segment lengths. Check the elbow, cuff and palm as the hand rises past the chin, moves across the forehead and returns. The available reach depends on head depth and sleeve width. This method assumes a front-facing gesture and open sides. Check reaches behind the back separately.

When the intended wrist position rises more than half a forearm length above the shoulder, the solver starts to restore the original projected reach. On a short-necked character, the eyes can sit less than a forearm length above the shoulders. The correction fades near the centre of the face so a gesture across the forehead can pass in front of the cheek. The final passes enforce contact clearance and link lengths.

When loading a `torsoContour` outfit the player measures the resting sleeve and torso at several heights. It rotates each resting upper arm at the shoulder to leave room for breathing and sway. It computes this offset once per outfit load. The dance starts from the animation's own rotations. Check the transition back to idle and both profiles, especially on round bodies or flared sleeves.

### Comparing raised wrists

With clear eyes, shoulders and wrists, the solver can retain a high reach even when the fingers disappear. The clavicle moves the shoulder while the upper arm and forearm share the remaining lift. For crossed arms and upper-body clips without visible ankles, it also measures the distance and order of the wrists relative to the shoulders. Near the mouth, check the position of the middle knuckle against the face.

On outfits with a torso contour, the final pass checks posed sleeve and finger samples against the head at the source keys and the export frame times. Review the frames immediately before and after contact. An arm folded behind the other can legitimately hide a hand.

With a registered face, `from-chat` locates each eye on the front texture and follows the skinned triangle using [barycentric coordinates](https://github.com/mrdoob/three.js/blob/dev/src/math/Triangle.js). It compares the projected wrist joint to the midpoint between the eyes at the nearest exported pose. The time lookup includes the final sample at the end of the source clip.

`checks.wristReview` counts the selected performer's observations in character-left, character-right order. `usable` requires in-frame eyes, wrist and same-side shoulder at or above the tracking threshold, with the shoulder below the eyes. Held frames are excluded. After a multi-person overlap, the tracker can follow the visible arm backwards from a clear detection. Check `motion.directionCoverage.trackedArms` against the video. When the wrist observations change, compare the counts with `wristReview.beforeTracking`. A recovered wrist does not establish the other dancer's finger pose or depth.

`aboveEyes` counts raised wrists. `missed` counts those the render lost and `extra` counts the inverse. Both fitting and review use the nearest exported pose, including the final pose. Check the approach and release around `firstReviewSeconds`. A wrist above the eyes may still fall short of an overhead reach. Review the elbow, palm orientation and fingertip height separately.

For a brief blink, compare both eyelid openings and the expression scores on the same exposure. A clear bilateral closure can last a single frame. Review downward glances, winks and blurred eyes separately.

### Surface checks

The chat review samples idle and dance separately. Each frame count below is a pair in character-left, character-right order. A frame with two contacts contributes to both sides. The first time is in seconds from the start of that mode.

| Frame counts | First occurrence | What to inspect |
| --- | --- | --- |
| `forearmCrossingFrames` | `firstForearmCrossingSeconds` | The distal 80% of the elbow-to-wrist segment crosses the torso. |
| `armTorsoIntersectionFrames` | `firstArmTorsoIntersectionSeconds` | The palm or lower sleeve cuts into the body or garment, even if the arm centre line is clear. |
| `armHeadIntersectionFrames` | `firstArmHeadIntersectionSeconds` | The same surfaces cut through the head or hair bound to the head bone. |

Generated garments with a lining have a separate `skirtLegIntersectionFrames` count and `firstSkirtLegSeconds` time when the leg meshes are present. Each affected frame counts once, even if both legs touch the cloth. Check the front of the skirt as the knee rises, the back as the heel folds up and both sides as the foot comes down. Watch the trim for folding and stretching. A clear space between the shoes does not establish clearance at the hem.

The player uses the hip and thigh weights of the generated garment to lift the front panel. Longer skirts also follow the sideways sweep of the shin. When an ankle rises behind the body, it pushes the rear panel out near the heel. Imported rigs without the generated garment layout retain their own skinning.

The surface tests group skinned triangles by bone weights. They skip the blended elbow, coplanar contact and the upper arm at the shoulder seam. A compact character with its face on the body reports contact there under the torso. Inspect flagged frames from the front and side to distinguish visible clipping from deliberately tucked clothing. Watch the full reach, return and idle loop before activation.

The geometry review uses [Three.js skinned positions](https://github.com/mrdoob/three.js/blob/dev/src/objects/SkinnedMesh.js) and the two-sided triangle convention in [Ray](https://github.com/mrdoob/three.js/blob/dev/src/math/Ray.js) and [its tests](https://github.com/mrdoob/three.js/blob/dev/test/unit/src/math/Ray.tests.js). The clearance pass adapts the distance correction approach in the [cloth example](https://github.com/mrdoob/three.js/blob/r124/examples/webgl_animation_cloth.html). For an independent surface check, update the skinned geometry before each [BVH refit](https://github.com/gkjohnson/three-mesh-bvh/blob/master/example/skinnedMesh.js).

## Balance and timing in a frontal shot

For video observations, `vrm-reference-motion --weight-shift` smooths joint directions within continuous shots. It estimates torso rotation and knee flexion and shifts the pelvis to reduce sliding at a supporting foot. The source timestamps stay fixed. Use `--broad-feet` to interpret sideways toe motion as a small turn on the floor. The chat workflow enables both. Check crossing legs and hands from several views, especially after an occlusion. A frontal image can hide depth changes.

For one motion shared across outfits, use both flags and repeat `--outfit-model other.vrm` for every additional outfit. The footwear solver combines the measured bounds of each left shoe and each right shoe in ankle space before solving the crossing steps. This follows [the Box3 union operation](https://github.com/mrdoob/three.js/blob/dev/src/math/Box3.js). All models need measured foot boxes and the same leg joints relative to the hips. Solve different rigs separately. Inspect the actual triangles for each outfit afterward, since a shared bounding box can leave extra space around narrower shoes.

Design references include [Animated Drawings' joint mapping](https://github.com/facebookresearch/AnimatedDrawings/blob/main/animated_drawings/model/retargeter.py), [KalidoKit's hip solver](https://github.com/yeemachine/kalidokit/blob/main/src/PoseSolver/calcHips.ts) and [Deep Motion Editing's foot contact handling](https://github.com/DeepMotionEditing/deep-motion-editing/blob/master/retargeting/models/IK.py).

Generated image models store each shoe's local centre and half extents in `extras.petgenFootBoxes`, left then right, in metres relative to the ankle. With both options enabled, the solver uses these dimensions to give adjacent feet lateral clearance. During a crossing, the ankle heights help estimate which foot passes in front. The solver rotates each bent leg without stretching it and keeps the sole heading. Earlier models and imported rigs without these measurements retain the previous foot behaviour. The rotation uses the same rigid-chain principle as the [Three.js IK example](https://github.com/mrdoob/three.js/blob/dev/examples/webgl_animation_skinning_ik.html) and [solver](https://github.com/mrdoob/three.js/blob/dev/examples/jsm/animation/CCDIKSolver.js).

The spacing pass projects each rotated shoe box onto the world axes, including its corners. It extends the peak correction to nearby samples before easing the step. This leaves room for short contacts without erasing the sign of a crossing. Check the planted foot for sliding and compare the stance with the dancer.

After spacing, the balance pass tracks the centre of the bottom face of each rotated shoe box. A slow, low ankle in the recording and a sole near the ground on the model give stronger support. Interpolated ankle samples carry no support weight. The solver adjusts hip travel sideways and in depth together, easing the release as the other foot takes over. It scales travel limits by leg length and keeps the depth correction close to zero because a frontal video gives little depth information. The design draws on [Deep Motion Editing's contact intervals](https://github.com/DeepMotionEditing/deep-motion-editing/blob/master/style_transfer/remove_fs.py).

To check sliding, compare the same patch of sole on consecutive frames where the source foot stays planted. Review the step into and out of each crossing as well. When both feet move relative to each other, one hip adjustment can only reduce the combined drift. The surface intersection check below measures a separate failure.

The chat review measures axis-aligned boxes around deformed feet and toes. `maxFootBoxOverlap` gives the largest shared volume divided by the smaller box volume. `footOverlapFrames` counts samples above 20%. Rounded surfaces can clear one another while their boxes overlap.

Inside the shared volume the review also checks both sets of triangle edges against the opposite surface. `footIntersectionFrames` counts samples with a crossing, including ones below the box threshold. `firstFootIntersectionSeconds` locates the first hit. A crossing requests review. The test uses triangles with at least half the skin weight on that foot or its toes at each corner. It can miss coplanar contact, full containment and intersections between samples. Compare the flagged step from another angle. References include the [Three.js ray test](https://github.com/mrdoob/three.js/blob/dev/src/math/Ray.js), its [two-sided tests](https://github.com/mrdoob/three.js/blob/dev/test/unit/src/math/Ray.tests.js) and [three-mesh-bvh triangle intersection](https://github.com/gkjohnson/three-mesh-bvh/blob/master/src/math/ExtendedTriangle.js).

## Foreground selection in chat

The chat flow keeps a source-frame index map for one continuous full-body track. The candidate needs visible torso landmarks in every frame of a single shot and central, full-body coverage in at least 90% of frames. Competing foreground detections, an abrupt torso displacement or another box covering the torso centre require review. Check the automatic map in the render directory against the video. An explicit track or frame map on the render command overrides automatic selection.

The distinction between tracking and subject choice follows [ByteTrack's association code](https://github.com/FoundationVision/ByteTrack/blob/main/yolox/tracker/byte_tracker.py) and [demo filters](https://github.com/FoundationVision/ByteTrack/blob/main/tools/demo_track.py). [Tracker tests](https://github.com/ultralytics/ultralytics/blob/main/tests/test_python.py) illustrate why detection order can change. The generator uses its own torso and shot checks.

## When hands sink into the chest or sleeves

Use `--front-contact` for an action with hands intended to pass in front of a clothed torso. This option uses the player stored in the selected revision and the original action, including when the revision already contains a fitted clip. It samples the skin along the chest's forward direction, eases toward the measured clearance, solves shoulder and elbow reach at fixed arm lengths and limits folded wrists. The solver works in the avatar's coordinate system through turns. It does not force one hand through the other during a crossing. It requires a skinned torso and two modeled hands.

```sh
python scripts/pet.py vrm-fit-motion --library pets --revision vrm-REVISION --outfit winter --action dance --front-contact --output winter-front.vrma
```

The report gives the number of sampled contact poses and the requested clearance on each side. Reach limits may leave some intersections. Check the exported frames and the live player for actual visibility, arm continuity and preservation of intended gestures. A raised hand beyond a head or a deliberately folded wrist can need a different pose. Use the volume method for contact from multiple directions.

### Raising a hand near the face

The chat workflow measures each wrist against the performer's eye line. When a wrist rises above the eyes, the solver tries to recover height lost while a sleeve moves around the head. The adjustment increases over the first five percent of the shoulder-to-eye distance. It follows the source timestamps and fades out within 80 ms of a gap in the observations. The final pass checks clearance and restores the two arm lengths.

Inspect the approach, the highest pose and the return. A broad cuff can still keep the hand away from the face. A standalone VRMA has no source video measurements, so fitting it with `vrm-fit-motion` preserves the ordinary contact solution. The fitted animation saved by `from-chat` already contains the corrections.

### Crossed wrists

When two cuffs overlap in the front view, pushing them past the torso can put the wrong hand on top. The fitter compares the projected wrist positions with the pose before contact correction. For a lowered arm reaching across the body, it also tries to recover the original spacing while preserving both arm lengths.

The fitter uses one solution for the entire overlap. It keeps the alternate reach only when the wrist order improves for at least two 60 Hz intervals, no new reversal appears, and the overall spacing error decreases. The report records the number of accepted overlaps in `stats.restoredWristSpans`. Check the result against the video. A correct wrist order alone cannot establish the exact fingertip position.

### Framing wide movements

The front-contact pass samples the skinned model at each fitted pose, including loose hair, footwear and flared sleeves. The report records `stats.motionExtent` as the horizontal diameter and vertical span around the resting centre, both in units of resting height. The horizontal measurement allows for rotation around the vertical axis.

When you build a library, each outfit takes the largest span along each axis across its fitted actions. The player uses that space in both idle and playback, so starting a clip does not change the zoom. A narrow desktop window can show a smaller figure than a widescreen export. Check `checks.dance.edgeFrames` on new actions. A nonzero count means some rendered pixels reached the edge of the review window.
