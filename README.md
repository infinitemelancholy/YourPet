# YourPet

[![Windows checks](https://github.com/infinitemelancholy/YourPet/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/infinitemelancholy/YourPet/actions/workflows/verify.yml)
[![License MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Turn a character image and a short motion video into a **2.5D desktop companion for Windows**. Attach an illustration or portrait in Codex, add the movement you want to capture, and preview the result before it appears on your desktop.

YourPet builds a rigged chibi character with a natural idle animation. One character can have multiple outfits and solo actions. The preview, desktop window and transparent **1920 × 1080, 60 fps** export use the same player.

New humanoid projects default to roughly three heads tall. Larger illustrated heads keep their proportions. Clothing length and hair length follow the reference. The generator estimates hidden surfaces from the artwork, so compare the side views with the original design.

[Quick start](#quick-start) · [Recording guide](#recording-guide) · [Command line](#command-line) · [Development](#development)

## Quick start

### 1. Prepare your computer

Use Windows x64 with Python 3.12, Node.js 22.12 or later, npm, Git, FFmpeg and FFprobe on `PATH`. Install Chrome or Edge with WebGL 2 enabled. The standalone window uses the Microsoft Edge WebView2 Evergreen Runtime.

For the chat workflow, use Codex with local command execution and image generation. If you already have a rigged model, you can [import a VRM](#import-a-vrm) directly.

### 2. Install the Codex skill

Run these commands in PowerShell. The installer backs up an existing copy of the skill before replacing it.

```powershell
git clone https://github.com/infinitemelancholy/YourPet.git
Set-Location YourPet
$source = (Resolve-Path 'skills/yourpet').Path
python "$source/scripts/install_skill.py" --source "$source"
```

Prepare the installed copy once. The first run downloads dependencies and the body, hand and face models. It also builds the player and motion fitter.

```powershell
$codexHome = if ($env:CODEX_HOME) { $env:CODEX_HOME } else { Join-Path $HOME '.codex' }
$skill = Join-Path $codexHome 'skills/yourpet'
$pet = Join-Path $skill 'scripts/pet.py'
python "$skill/scripts/setup_models.py" --core --dwpose --gestures
python $pet vrm-setup
```

### 3. Attach an image and a video

Start a chat in Codex, attach both files and describe the action. The installed skill name is `$yourpet`.

> $yourpet Create a chibi desktop pet from this portrait. Keep the glasses and jacket. Use the short clip for the wave and head tilt. Show me the preview and export a transparent 1080p60 video.

An image alone is enough to start an idle pet. Add a clip for a single gesture, a sequence of movements or a full dance. If several people appear, identify the performer and the section to use.

Codex prepares the character artwork, checks the subject and runs the generator. The first pass can require a correction to the cutouts or a decision about who to follow. Rendering leaves the active desktop pet unchanged.

## Recording guide

**Use an HD source in which you can see the eyes, mouth and fingers during the action.** Prefer a native 1080p recording with steady light and a fixed camera. Pause at the fastest turn and check that you can tell which way the palm faces. A large video frame can still contain a very small performer.

| Motion | Framing | What to check |
| --- | --- | --- |
| Wink or head tilt | Head and shoulders | Both eyelids and the mouth stay sharp as the head moves. |
| Wave, wrist turn or hand near the mouth | Upper body | Keep elbows, wrists and fingertips in view. Show the hand before and after it crosses the face. |
| Full dance | Head to toe | Leave room above raised hands and below the shoes. Keep the performer large in the frame. |

For an example of framing, see [Mónica signing Spanish Sign Language by WIKITONGUES](https://commons.wikimedia.org/wiki/File:WIKITONGUES-_M%C3%B3nica_signing_Spanish_Sign_Language.webm) ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)). Open the 1920 × 1080 original and watch **00:04–00:08**. The camera holds both hands and the face in the same shot. This example illustrates visibility and timing. YourPet does not translate sign language.

Keep the original frame rate. The exporter samples a 60 fps timeline. It renders the default frame at 3840 × 2160 and downsamples it to 1920 × 1080 with transparency. This smooths fine edges. It cannot recover details hidden by blur, cuts or occlusion. Check short expressions, hand contact and fast turns against the source before installing a character.

### What the player can reproduce

For a humanoid, YourPet estimates which side of each hand faces the camera, bends the wrist and curls the five fingers separately. The face follows head tilt, gaze, eyelids, eyebrows and lip movement. A close-up can drive a wink while the arms rest. Compact mascots keep their original paws. Imported models can only play the joints and expressions they provide.

### How the character is built

1. Fit a resting skeleton to the character's proportions. A portrait uses the default chibi proportions for the missing body. The generator adjusts the shoulder and wrist attachments to the illustrated sleeves.
2. Separate visible features in the artwork. The generator traces each eye and the thin fold above the lashes, locates the mouth and cheeks, and looks for seams, cuffs, shoe boundaries and separate locks of hair.
3. Build and skin the meshes. The generator fits sections through the torso, sleeves and legs. It wraps the front and back panels around the garment and leaves the hem open. Long hair follows the head near the roots and the torso below the shoulders. Each eye has its own morph target.

For a humanoid, Codex can derive a second [sheet of side views](skills/yourpet/references/chat-profiles.md) from the same character image. These views supply head depth, sleeve and shoe profiles and the fabric along the sides. You still attach just the character and the motion clip. Compare the result with the original during a slow turn. Hidden details are estimates, and the two limbs share one side illustration.

The render receipt lists the fitted joints under `skeleton` and the resulting mesh names under `surfaces`. Review the blink at normal speed and paused halfway. Check that bangs, glasses and eyebrows stay in place. `motion.gestureCoverage.softEyes` counts frames with low detail around the eyes. YourPet reduces the blink strength on those frames to limit false closures.

For custom eyelash shapes and lip artwork, Codex can prepare an optional [six-expression sheet](skills/yourpet/references/chat-expressions.md). The player measures the lashes in the two closed-eye portraits and applies their shape to each fitted eyelid. A new video can reuse the same artwork.

The [hand](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) and [face](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) models run locally. Check `motion.gestureCoverage` for the number of source frames with usable measurements. When a hand turns edge-on or disappears, the player may lose the palm direction or finger pose. Long sleeves and short arms can change where the fingers meet the face.

## Command line

The CLI returns JSON. Run the following commands in the same PowerShell session as the installation step. Replace the example file names with local paths.

```powershell
$pair = @('--image', 'portrait.png', '--video', 'gesture.mp4')
$result = python $pet from-chat @pair | ConvertFrom-Json
$result.status
```

| Status | Next step |
| --- | --- |
| `needs_artwork` | Create and inspect the transparent [humanoid sheet](skills/yourpet/references/chat-sheet.md) or [compact sheet](skills/yourpet/references/chat-compact.md). Run the same command with `--sheet parts.png`. For a humanoid, use `profilePrompt` to draw the matching side views and pass `--profiles sides.png` with the sheet. |
| `needs_subject_review` | Check the reported tracks. Pass `--actor-track-id` for one stable subject or `--selection` with a reviewed frame-to-person mapping. |
| `rendered` | Open `output.path` for the silent transparent WebM. Inspect `checks` and play the complete action before activating the revision. |

The chat workflow handles the artwork and selection steps. When using the CLI directly, supply those intermediate files yourself. Repeating the same input pair reuses the local project. Use `--body compact` for a mascot with a single head-and-body silhouette, two arms and two legs. Other body plans need a custom rig.

### Inspect the result

```powershell
$result = python $pet from-chat @pair --sheet 'parts.png' | ConvertFrom-Json
if ($result.status -eq 'rendered') {
    $result.output.path
    $result.motion.gestureCoverage
    $result.checks | ConvertTo-Json -Depth 8
    python $pet vrm-preview --library $result.library --revision $result.revision
}
```

Open the local URL printed by the preview server. Check the front, both profiles, the back and the return to idle. Stop the server with Ctrl+C. For a separate transparent desktop window, run the following command.

```powershell
python $pet vrm-window --library $result.library --revision $result.revision --outfit default
```

A render can finish with `checks.needsReview` set. Start at each reported `firstReviewSeconds`. Compare raised wrists, sleeves and feet with the source. `motion.heldFrames` counts source frames without a selected person. `motion.directionCoverage` distinguishes directly observed, supported, interpolated and fallback limb directions. See [motion fitting and review](skills/yourpet/references/vrm-motion-fit.md) for the measurements.

### Import a VRM

Use a VRM 1.0 model with embedded textures and a VRMA motion. Repeat `--model` for additional outfits or `--action` for more clips.

```powershell
$library = Join-Path $env:LOCALAPPDATA 'CodexPetGenerator/my-pet'
$build = python $pet vrm-build --library $library --model default 'pet.vrm' --action wave 'Wave' 'wave.vrma' | ConvertFrom-Json
python $pet vrm-preview --library $library --revision $build.revision
python $pet vrm-export --library $library --revision $build.revision --outfit default --action wave --output 'wave.webm'
```

For the Codex companion window, follow the [desktop setup and rollback guide](skills/yourpet/references/codex-target.md). Activate a reviewed revision with `vrm-activate`. Use `vrm-rollback` to restore the previous revision in that library. Live frame rate depends on the machine and the host window.

## Development

The [Python generator](skills/yourpet/scripts/petgen/) imports artwork and motion, builds the rig and writes versioned character libraries. The [offline fitter](skills/yourpet/assets/vrm-fit/) adjusts motion for each outfit. The [Three.js player](skills/yourpet/assets/vrm-player/) runs the preview, desktop and export paths.

Run the following checks from the repository root. The smoke test builds a synthetic character and renders it in a browser. It uses no private character files.

```powershell
python -m pip install pytest
python skills/yourpet/scripts/setup_models.py --core
$env:PYTHONPATH = Join-Path $env:LOCALAPPDATA 'CodexPetGenerator/deps'
python -m pytest tests -q
python skills/yourpet/scripts/pet.py vrm-setup
node --test --test-concurrency=1 tests/*.cjs
python tests/vrm_smoke.py
```

More detail is available in the [skill guide](skills/yourpet/SKILL.md), [image modeling guide](skills/yourpet/references/vrm-image-model.md), [part inspection guide](skills/yourpet/references/vrm-part-review.md) and [layered project format](skills/yourpet/references/project-contract.md).

## Contributing

Open an [issue](https://github.com/infinitemelancholy/YourPet/issues) with the command, expected result, actual result and first affected timestamp. Include a minimal example you have permission to share. Remove personal paths and identifiers from logs.

Base pull requests on `main`. Keep fixes independent of a specific character, song or timestamp. For a visual change, include the checks you ran and compare a second character and a different clip. Note any remaining failures.

Local projects, cached models and renders live under `%LOCALAPPDATA%\CodexPetGenerator` by default. Keep personal images, reference videos, model weights, generated pets and installation backups out of Git. Review the sharing settings of any service you use for artwork.

## License

YourPet is released under the [MIT License](LICENSE). See [NOTICE](NOTICE) for third-party components. Character designs, recordings and external model weights retain their own terms.
