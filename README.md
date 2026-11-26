# G-Figure

Give it a photo of a person, any background, head to toe. It cuts the person
out, guesses their shape and skeleton, invents what their back looks like, and
hands you a 3D figure that can dance and flop around like a ragdoll.

Ninth model of the G family. Same rule as the rest: every network is trained
from zero on free Kaggle GPUs, with no pretrained weights anywhere. It is not
meant to be good. It is meant to try hard to be photorealistic and be funny
wherever it fails.

## How it works

Four small networks, run one after another in the browser:

| Net | Input | Output | Trained on |
| --- | --- | --- | --- |
| A, cut-out | photo | person mask + 17 keypoints | COCO 2017 person masks and keypoints (real photos) |
| C, shape | mask + keypoint heatmaps | front depth, back depth, body parts, joint depths | Ludki, procedural people (synthetic) |
| D, back | photo crop + mask | photo of the person's back | DeepFashion In-shop front/back pairs (real photos) |
| App | everything above | textured, rigged mesh | - |

The front of the figure is the photo itself, so it is as photorealistic as the
photo. The shape network never sees colours, only the silhouette and the
skeleton, so the synthetic look of its training people cannot leak into the
result.

## Ludki

`gfigure/ludki.py` builds people out of signed distance fields: tapered capsules
for limbs, ellipsoids for the torso and head, smooth unions between them,
clothes as offsets with sleeve and trouser lengths, hair as a cut shell, plus
skirts, ponytails, hats and backpacks. Every person gets a random body, a pose
from 13 presets or a fully random one, and a camera yaw. `gfigure/kernels.py`
sphere-traces each pixel from the front and from the back with Numba, which
gives the front depth, the back depth and the body part under each pixel.

On an Intel MacBook Pro with two threads it renders twelve 192 px people in
under a second.

```
.venv/bin/python tools/podglad.py --n 12 --res 192
```

No human scans or parametric body models are used. Every person is built from
code.

## Data and licences

- COCO 2017 annotations: CC BY 4.0. Images are used for training only and are
  not redistributed.
- DeepFashion In-shop: non-commercial research use. G-Figure is a free,
  non-commercial project.

## Status

Ludki generator done. Next: network A on COCO, then C on Ludki, then D, then
the app.

## Setup

Python 3.11 (Numba 0.60 is the last release with Intel macOS wheels):

```
python3.11 -m venv .venv
.venv/bin/pip install "numba==0.60.0" "numpy<2.1" pillow
```

MIT licence.
