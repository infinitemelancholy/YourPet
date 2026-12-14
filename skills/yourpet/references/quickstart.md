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

Attach front, back and profile views of the same character in the same outfit. Full-length views in a matching standing pose work best. Keep the original video timing and identify the performer if there are several people.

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

The `views` field lists the original references. With a usable standing profile, `viewFit` reports `measured` for a new humanoid. The model uses silhouette widths for skull depth and the curve of long hair over clothing. When the figure cannot be isolated, `artwork` means the generated cutouts supply the shape. Check both profiles before activation.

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

In the same conversation, ask Codex to keep the reviewed character and change the outfit. The original head, hair, headwear, expressions, hands and joints stay with the character. A [six-piece outfit sheet](chat-outfit.md) supplies front and back garment panels, sleeves and legs. For the [outfit profile](chat-outfit-profiles.md), draw only the dressed torso, sleeve and leg. Hair can drape differently over the new clothes.

```powershell
$change = @('--image', 'new-coat.png', '--video', 'gesture.mp4', '--workspace', 'winter')
$request = python $pet from-chat @change --outfit-of $result.workspace | ConvertFrom-Json
# Prepare the six pieces using the returned pose and outfit prompt.
$winter = python $pet from-chat @change --sheet 'coat-pieces.png' --profiles 'coat-profile.png' | ConvertFrom-Json
```

Give each outfit a separate workspace. Use the original portrait for a text-described costume. To adjust the hem, change the middle value of the original three `--proportions` numbers. Check the cuffs, shoulders and moving skirt.

For a different hairstyle or headpiece, use `--rig-of $result.workspace` with a complete eight-piece sheet and four profiles. The workspace keeps the character’s skeleton, hands and portrait. It fits the face to the new headpiece in model coordinates. `rigRevision` identifies the original character and `eyeScale` reports the horizontal and vertical adjustment of the painted eyes. Compare outfits at the same camera scale. Check blinks, cheek edges and glasses. The player moves the hem with the hips and thighs. Check the lining during a turn and watch it settle.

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
