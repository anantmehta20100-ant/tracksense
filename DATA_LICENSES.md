# Data and model licences

Checked on 30 December 2026. No dataset image or video is committed to this repository.

## Used

| What | From | Licence | Used for |
| --- | --- | --- | --- |
| COCO 2017 annotations | cocodataset.org | CC BY 4.0 | Training labels (train2017), test labels (val2017) |
| LVIS v1 annotations | lvisdataset.org | CC BY 4.0, plus the COCO terms | Plate labels, test labels, cutout outlines |
| COCO and LVIS photos | Flickr, one licence per photo | See below | Training and testing |
| Ultralytics code and YOLO26n-seg weights | github.com/ultralytics | AGPL-3.0, or a paid licence | Detector and starting weights |
| DM Serif Display, DM Sans, JetBrains Mono | Fontsource packages | SIL OFL 1.1 | Frontend |

### Photo licences, counted from the COCO metadata

| Licence | Training photos | Tuning photos |
| --- | --- | --- |
| CC BY-NC-SA 2.0 | 587 | 39 |
| CC BY-NC-ND 2.0 | 541 | 31 |
| CC BY 2.0 | 311 | 28 |
| CC BY-NC 2.0 | 254 | 25 |
| CC BY-SA 2.0 | 205 | 18 |
| CC BY-ND 2.0 | 79 | 9 |
| No known copyright restrictions | 4 | 0 |
| Total | 1981 | 150 |

Synthetic clips and stills paste 176 cutouts from 149 photos. Photos with a no derivatives licence were left out of the
cutouts. `assets/cutouts.json` stores the image number, licence number and outline of each one, so every photo can be traced.
Many of them are non commercial.

## What this means

- **`weights/tracksense-seg.pt` should be treated as non commercial and AGPL-3.0.** It was tuned from AGPL weights on photos
  that are mostly non commercial. A commercial product needs new training data and an Ultralytics licence.
- The original YOLO26n-seg weights were themselves trained on COCO.

## Not used

| What | Why |
| --- | --- |
| EPIC-KITCHENS VISOR (CC BY-NC 4.0) | Evaluation only. Its host was not reachable. See QUESTIONS.md |
| Roboflow kitchen datasets | Need `ROBOFLOW_API_KEY`, which is not set |
| COM Kitchens | Needs an application by the owner. See QUESTIONS.md |
