# YourPet

[![Windows checks](https://github.com/infinitemelancholy/YourPet/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/infinitemelancholy/YourPet/actions/workflows/verify.yml)
[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Turn character photos or illustrations and a video into a **3D desktop pet** in Codex. YourPet builds a chibi character with a hand-drawn look, then maps the performer's gestures, expressions and dance steps onto its skeleton.

Preview the character from any angle, change outfits, or export a transparent **1080p 60 fps WebM**. Already have a rigged character? [Import a VRM](skills/yourpet/references/quickstart.md#import-a-vrm).

[Install several pets](skills/yourpet/references/quickstart.md#switch-pets) and switch between them in the music menu. They share actions and keep separate wardrobes.

## Install

On Windows x64, open PowerShell with [the prerequisites](skills/yourpet/references/quickstart.md#requirements) installed.

```powershell
git clone https://github.com/infinitemelancholy/YourPet.git
Set-Location YourPet
$source = (Resolve-Path 'skills/yourpet').Path
python "$source/scripts/install_skill.py" --source "$source"
```

## Create a pet

In a new Codex chat, attach the images of your character together. Full-length front, back and side views establish the shape. Close-ups help match the face, hair, clothing and accessories. You can start with a single image and add views later. Include a video for the action you want the pet to learn.

> $yourpet Keep the freckles, braids and jacket. Follow the head tilt and wink in the clip. Export a transparent video.

For a dance, use a clear, continuous shot from head to toes. Keep both feet in frame through turns and jumps. For a short gesture, frame the face or hands closely enough to see the details. Codex shows the finished preview before you switch pets. Ask to see the work in progress if you want to review drafts.

[Setup and usage](skills/yourpet/references/quickstart.md) · [3D modeling](skills/yourpet/references/vrm-image-model.md) · [Motion fitting](skills/yourpet/references/vrm-motion-fit.md) · [MIT license](LICENSE) · [Third-party notices](NOTICE)
