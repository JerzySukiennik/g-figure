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

- Ludki generator: done.
- Net A (cut): trained on COCO for 4 h, mask IoU 0.78 and 77% of keypoints within 5% of the crop on validation.
- Net C (shape): trained on Ludki for 3.5 h, depth L1 0.033 and 92% body parts on validation.
- Net D (back): v2 trained on 429 strictly filtered DeepFashion front/back pairs plus 8,000 Ludki pairs. Backs of heads come out as hair and clothes carry over, patterns stay blurred. v1, trained on 3,303 loosely filtered pairs, learned from back shots that were often close-ups of legs and came out muddy.
- App in `web/`: photo in, rotatable 3D figure out in about 5 s on a laptop, Studio and Bryce looks, GLB download. The figure gets a 17-bone skeleton from the keypoints and their predicted depth, skin weights from the predicted body parts (front and back), three procedural dances and a Rapier ragdoll with the camera following it.

Live at https://g-figure.gzowo.fun. To run it locally, serve the repo root with any static server and open `/`. The ONNX files in `models/` are int8 quantized (33 MB for all three nets); the fp32 originals are about four times larger and differ by under 1% on the mask and a few millimetres in depth.

## Setup

Python 3.11 (Numba 0.60 is the last release with Intel macOS wheels):

```
python3.11 -m venv .venv
.venv/bin/pip install "numba==0.60.0" "numpy<2.1" pillow
```

MIT licence.
