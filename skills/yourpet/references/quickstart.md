# Using YourPet

## Requirements

Use Windows x64, Python 3.12, Node.js 22.12 or later, npm, Git, FFmpeg and FFprobe on `PATH`. Preview and export use a WebGL 2 browser (Chrome or Edge). Install the Microsoft Edge WebView2 Evergreen Runtime for the transparent window. The Codex workflow uses local commands and the built-in image tool.

Follow the [installation instructions](../../../README.md#install). The installer backs up an existing skill. On first use, Codex can prepare the models and build the player. To do this yourself, run the following in PowerShell.

```powershell
$codexHome = if ($env:CODEX_HOME) { $env:CODEX_HOME } else { Join-Path $HOME '.codex' }
$skill = Join-Path $codexHome 'skills/yourpet'
$pet = Join-Path $skill 'scripts/pet.py'
python "$skill/scripts/setup_models.py" --core --dwpose --gestures --pose-depth
python $pet vrm-setup
```

## From chat attachments

Attach the views of one character in the same outfit together. Use full-length front, back and profile views in a matching standing pose for shape. Include extra angles or close-ups for the face, hair, seams and accessories. Keep the original video timing and identify the performer if there are several people.

To inspect the proposed skeleton before preparing artwork or choosing a clip, run `python scripts/pet.py from-chat --image front.png --back back.png --side side.png` from the skill folder. Omit unavailable views. A front image is enough to begin. Add `--body compact` for a continuous head and belly. This reads the image without creating a project. A `headFit` of `template` uses default proportions. For a compact body, `bodyFit` uses the gap between the feet or a dark outline separating two touching shoes down to their soles. It reports `unresolved` if neither cue is clear. The reach stays provisional until the separate limb artwork is available. The `required` list describes the inputs for the motion workflow.

- For a dance, keep the whole body and the ground in view. Choose a steady, continuous shot. Pause at the fastest movement and check that you can distinguish the hips, knees, heels and toes. A three-quarter view helps when a limb moves towards the camera.
- For a hand gesture, show the wrist, palm and fingertips throughout the movement. Include the elbow and waist for a hand on the hip. Show the approach and release for hand-to-face contact.
- For a wink or a change in expression, a close-up that shows both eyes and the head tilt is enough.

If an important detail is hidden or blurred, pick a clearer take or attach a close-up of that movement. Exporting at 60 fps cannot recover missing source detail.

Codex uses the references to plan the skeleton, prepare the [parts](chat-sheet.md) and [side views](chat-profiles.md), and inspect the result. The generator builds a skinned VRM with separate meshes for features such as eyelids, locks, cuffs and shoes. A portrait supplies little information about the body. Compare inferred proportions and hidden surfaces with the design you want.

## Run the commands directly

The CLI returns JSON. Keep the PowerShell variables from setup. Substitute actual input files. When using the CLI outside chat, prepare the artwork returned in the request yourself.

```powershell
$pair = @('--image', 'front.png', '--back', 'back.png', '--side', 'side.png', '--video', 'gesture.mp4')
$request = python $pet from-chat @pair | ConvertFrom-Json
$request.status
```

Use `--image` for the front and `--back` for the rear of the same outfit. If the rear is missing, `needs_back` asks for that view before creating new artwork. A reviewed `--sheet` can supply its own rear views. For a lined veil or hood, pass the isolated rear exterior as `--outer-layer` alongside `--back`. Use transparency or a plain background. The texture comes directly from the isolated image.

For a garment in a scene, use `--outer-region outline.json` instead of `--outer-layer`. Codex traces the visible exterior on the rear view. The file is a JSON array of at least three `[x, y]` points in pixel coordinates, starting from the upper left of the upright image. The player uses the same rear texture for the covered head and the hanging cloth.

Add `--detail face.png --detail collar.png` to include extra references. The `views` field lists each distinct reference for the artwork step. Use the full-length views for measurements and the detail images for matching paint and parts. Repeating or reordering close-ups keeps the same reference set.

To add an angle or detail later, pass `--workspace` with the previous project, the original front and clip, and the extra images. The project keeps its previous release while you review artwork for the updated reference set. Supply the reviewed sheet and matching profiles to build the next release. Use a separate workspace to replace an existing view or switch outfits.

With a usable standing profile, `viewFit` reports `measured` for a new humanoid. The model uses silhouette widths for skull depth and the curve of long hair over clothing. When the figure cannot be isolated, `artwork` means the generated cutouts supply the shape. Check both profiles before activation.

| Status | Next step |
| --- | --- |
| `needs_artwork` | Use `skeleton`, `prompt` and `profilePrompt` for a humanoid. Resume with `--sheet parts.png --profiles sides.png`. Without profiles the generator estimates thickness. |
| `needs_subject_review` | Inspect the tracks. Pass `--actor-track-id` for one stable track or `--selection` for reviewed source-frame choices. |
| `rendered` | Inspect the result and the reported review times. The current desktop binding stays in place. |

```powershell
$result = python $pet from-chat @pair --sheet 'parts.png' --profiles 'sides.png' | ConvertFrom-Json
if ($result.status -eq 'rendered') {
    $result.output.path
    $result.checks | ConvertTo-Json -Depth 8
    python $pet vrm-preview --library $result.library --revision $result.revision
}
```

Stop the preview server with Ctrl+C. To try the standalone window, run `python $pet vrm-window --library $result.library --revision $result.revision --outfit default`. See the [desktop guide](codex-target.md) before activation or rollback.

Review the original and rendered clip at matching times. Check the indicated eye during a wink, the wrist and fingertips near the face, both feet and the return to idle. Look at the side and back during a turn. A 60 fps export smooths playback. It cannot recover details lost to motion blur or occlusion. The output is silent. See [motion review](vrm-motion-fit.md) for the difference between source coverage, modeled contacts and visible occlusion.

## Change clothes

For a single sheet with two full-length silhouettes, place the side view on the left and the rear view on the right. Leave space between them and pass the same file to `--side` and `--back`. The generator measures each silhouette separately.

In the same conversation, ask Codex to keep the reviewed character and change the outfit. The original head, hair, headwear, expressions, hands and joints stay with the character. A [six-piece outfit sheet](chat-outfit.md) supplies front and back garment panels, sleeves and legs. For the [outfit profile](chat-outfit-profiles.md), draw only the dressed torso, sleeve and leg. Hair can drape differently over the new clothes.

```powershell
$change = @('--image', 'new-coat.png', '--video', 'gesture.mp4', '--workspace', 'winter')
$request = python $pet from-chat @change --outfit-of $result.workspace | ConvertFrom-Json
# Prepare the six pieces using the returned pose and outfit prompt.
$winter = python $pet from-chat @change --sheet 'coat-pieces.png' --profiles 'coat-profile.png' | ConvertFrom-Json
```

Give each outfit a separate workspace. Use the original portrait for a text-described costume. To adjust the hem, change the middle value of the original three `--proportions` numbers. Check the cuffs, shoulders and moving skirt.

For a different hairstyle or headpiece, use `--rig-of $result.workspace` with a complete eight-piece sheet and four profiles. The workspace keeps the character’s skeleton, hands and portrait. It fits the face to the new headpiece in model coordinates. `rigRevision` identifies the original character and `eyeScale` reports the horizontal and vertical adjustment of the painted eyes. Compare outfits at the same camera scale. Check blinks, cheek edges and glasses. The player moves the hem with the hips and thighs. Check the lining during a turn and watch it settle.

## Switch pets

Ask Codex to install your finished characters together. Open **♫ → 选桌宠**, then choose a name. The current action ends and the selected pet appears in its last outfit for this session. Use the same menu to play any shared action or change that pet’s clothes.

Each project still builds one pet. To assemble a local collection from two reviewed releases, run these commands from the skill directory with the library paths and revisions from your builds.

```powershell
python scripts/pet.py vrm-collect --library ./collection `
  --pet sky "Sky" ./sky/library "SKY_REVISION" `
  --pet dawn "Dawn" ./dawn/library "DAWN_REVISION"
python scripts/pet.py vrm-activate --library ./collection --revision "COLLECTION_REVISION"
```

Start the native player against the collection, or activate the new revision in the library it already watches. To change the lineup, repeat the collection command with every pet you want. The source projects keep their own files. The collection names outfits by pet ID and outfit ID, for example `sky.default`.

Matching motion files share one entry. Independent solves of the same fully tracked solo performance can also share an entry. Each outfit keeps its own motion fit. If an outfit lacks a fit, the player retargets the shared VRMA. Check reach, feet and clothing on every pet before installing. For a manually assembled library, add `--pet sky "Sky" coat "Winter coat"` to `vrm-build` once per model and supply a distinct outfit ID for each model.

## Import a VRM

Use a VRM 1.0 model with embedded textures and a VRMA action. Repeat `--model` for more outfits and `--action` for more clips.

```powershell
$library = Join-Path $env:LOCALAPPDATA 'CodexPetGenerator/my-pet'
$build = python $pet vrm-build --library $library --model default 'pet.vrm' --action wave 'Wave' 'wave.vrma' | ConvertFrom-Json
python $pet vrm-preview --library $library --revision $build.revision
python $pet vrm-export --library $library --revision $build.revision --outfit default --action wave --output 'wave.webm'
```

## Development

Use the [Windows checks](../../../.github/workflows/verify.yml) from the repository root. The smoke test builds and animates a synthetic rig. For visual changes, also compare full playback on a second character and a different action. Keep fixes independent of character names and video timestamps.

Private work defaults to `%LOCALAPPDATA%\CodexPetGenerator`. Keep personal images, recordings, generated characters, weights, logs and backups outside Git. Codex tools may process attachments online. Share only examples you have permission to publish. The [MIT license](../../../LICENSE) covers the project code. See [NOTICE](../../../NOTICE) for third-party components.
