# YourPet

[![Windows checks](https://github.com/infinitemelancholy/YourPet/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/infinitemelancholy/YourPet/actions/workflows/verify.yml)
[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Turn character photos or illustrations and a video into a **3D desktop pet** in Codex. YourPet builds a chibi character with a hand-drawn look, then maps the performer's gestures, expressions and dance steps onto its skeleton.

Preview the character from any angle, change outfits, or export a transparent **1080p 60 fps WebM**. Already have a rigged character? [Import a VRM](skills/yourpet/references/quickstart.md#import-a-vrm).

## Install

On Windows x64, open PowerShell with [the prerequisites](skills/yourpet/references/quickstart.md#requirements) installed.

```powershell
git clone https://github.com/infinitemelancholy/YourPet.git
Set-Location YourPet
$source = (Resolve-Path 'skills/yourpet').Path
python "$source/scripts/install_skill.py" --source "$source"
```

## Create a pet

Open a new Codex chat, attach front, back and side views of your character and an action video. A single portrait also works.

> $yourpet Keep the freckles, braids and jacket. Follow the head tilt and wink in the clip. Show me the desktop preview and export a transparent video.

For a dance, keep the whole performer in frame. For a gesture, get close enough to see the eyes and fingertips. Codex prepares the artwork and runs the generator. You can review the result before changing your active pet.

[Setup and usage](skills/yourpet/references/quickstart.md) · [3D modeling](skills/yourpet/references/vrm-image-model.md) · [Motion fitting](skills/yourpet/references/vrm-motion-fit.md) · [MIT license](LICENSE) · [Third-party notices](NOTICE)
