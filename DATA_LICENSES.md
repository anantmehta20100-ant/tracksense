# Data and model licences

Checked on 30 December 2026. No dataset photo or video is committed to this repository. The one exception is the screenshot `docs/chain.png`, which shows cutouts from the four photos listed below.

## Used

| What | From | Licence | Used for |
| --- | --- | --- | --- |
| COCO 2017 annotations | cocodataset.org | CC BY 4.0 | Training labels (train2017), test labels (val2017) |
| LVIS v1 annotations | lvisdataset.org | CC BY 4.0, plus the COCO terms | Plate labels, test labels, cutout outlines |
| COCO and LVIS photos | Flickr, one licence per photo | See below | Training and testing |
| Ultralytics code and YOLO26n-seg weights | github.com/ultralytics | AGPL-3.0, or a paid licence | Detector and starting weights |
| DM Serif Display, DM Sans, JetBrains Mono | Fontsource packages | SIL OFL 1.1 | Frontend, labels in the video (`assets/JetBrainsMono-Medium.ttf`) |
| YOLO26n-cls weights | github.com/ultralytics | AGPL-3.0, or a paid licence | ReID experiment only, not used by the app |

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

### Photos in the screenshot

Cut out, recoloured, resized and placed on a drawn background. COCO names no authors. The links lead to the photos on Flickr.

| Item | COCO val2017 image | Licence | Photo |
| --- | --- | --- | --- |
| plate a | 3845 | Attribution-NonCommercial License | http://farm1.staticflickr.com/221/492343191_d3a6407668_z.jpg |
| plate b | 286908 | Attribution-NonCommercial License | http://farm6.staticflickr.com/5489/9626805519_f432b6471d_z.jpg |
| bowl | 286908 | Attribution-NonCommercial License | http://farm6.staticflickr.com/5489/9626805519_f432b6471d_z.jpg |
| cup | 192904 | Attribution-NonCommercial License | http://farm8.staticflickr.com/7220/7406078162_7f14d50d38_z.jpg |
| spoon | 192904 | Attribution-NonCommercial License | http://farm8.staticflickr.com/7220/7406078162_7f14d50d38_z.jpg |
| fork | 452084 | Attribution License | http://farm4.staticflickr.com/3702/10209222973_bda6223a9f_z.jpg |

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
