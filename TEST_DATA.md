# TrackSense test data

The owner cannot record videos yet. No public clip was found that shows two identical forks being covered by a hand, or a scripted fork to plate to bowl chain, with ground truth. So use real datasets for detection and realism, and generate the exact test scenes synthetically.

Links were looked up on 30 December 2026. Check each licence before downloading and record it in DATA_LICENSES.md.

## 1. LVIS: main source for detection and cutouts

1. Docs: https://docs.ultralytics.com/datasets/detect/lvis
2. Has 1,203 classes on COCO images with segmentation masks. No API key needed.
3. The full Ultralytics download is about 20 GB. Prefer the annotation files plus only the images that contain fork, knife, spoon, bowl, cup and plate. Look classes up by name, not by number.
4. Avoid leakage: the baseline was pretrained on COCO train2017, and part of the LVIS val split comes from those images. Evaluate only on LVIS minival, which is COCO val2017, and never train on it.
5. LVIS does not label every object in every image. Respect its "not exhaustive" and "negative category" fields when evaluating.

## 2. Roboflow Universe: optional extra training images

Use only if `ROBOFLOW_API_KEY` is in `.env`. Otherwise skip it without asking.

1. https://universe.roboflow.com/cups-lorip/object-recognition-3g45g (about 1,100 images: cup, spoon, fork, knife, CC BY 4.0)
2. https://universe.roboflow.com/kitchenobjectdetection/kitchen-object-detection-acyvk (389 images, includes plate and bowl, check the licence)

Inspect label quality and remove duplicates before mixing these in.

## 3. EPIC KITCHENS VISOR: real hands and occlusion

1. Info: https://epic-kitchens.github.io/VISOR/
2. Download: https://data.bris.ac.uk/data/dataset/2v6cgv1x04ol22qp9rm9x2j6a7
3. Real kitchen video with masks for hands and objects, plus labels for which object a hand is touching. The full set is 28.4 GiB, so fetch a small subset with cutlery and dishes.
4. Limits: the camera is worn on the head and moves, and contact labels are hand to object, not object to object. Use it as a check on hand detection and occlusion, not as proof of the top down setup.
5. Non commercial licence. Use for evaluation only, and do not train shipped weights on it.

If the download fails or needs a sign in, log it and continue.

## 4. Do not use

1. Pexels: its terms bar using its content to train or evaluate ML models without permission.
2. COM Kitchens (https://www.nii.ac.jp/dsc/idr/en/rdata/COM_Kitchens/): real overhead kitchen video and the closest match, but it is limited to academic research and needs an application with an institution and principal investigator. List it in QUESTIONS.md as something the owner could apply for through school.
3. Random YouTube downloads.

## 5. Synthetic scenes: the main test set

Write `make_scenes.py` to render 720p, 30 fps top down clips with OpenCV.

1. Cut objects out of LVIS images using their masks. Choose clean, unoccluded, near top down examples and check them by eye. If too few are usable, render simple 3D models in Blender instead.
2. Take cutouts for test clips from minival images only, so they are never seen in training.
3. Place them on varied counter textures with shadows, lighting changes, motion blur and camera noise.
4. Animate a hand and forearm that moves objects and covers them. Use hand cutouts with a licence that allows it, or a rendered hand.
5. Save ground truth per frame: object ID, class, box, mask, visible fraction, and every contact with start and end time.
6. Use fixed random seeds so results can be repeated.

Clips to create:

1. `moving`: 10 clips of mixed cutlery and dishes moving with no contact.
2. `identical_forks`: 20 clips of two forks made from the same cutout. A hand covers one or both, 5 times per clip. In half the clips the forks move while covered, including swapping places.
3. `contact_chain`: 10 clips. The fork touches plate A, then the bowl, then plate B. A spoon and a cup are present and never touched. Source is plate A.
4. `near_miss`: 10 clips where objects pass close without touching.
5. `wrong_order`: 5 clips where the fork touches plate B first and plate A afterwards. Plate B must stay uncontaminated.

Tune on half of each group and report results on the other half.

If two identical forks swap places while fully hidden, no camera can know which is which. The correct output there is "uncertain", and it should be scored that way.

## 6. What this proves

Good synthetic scores show the logic works. They do not show accuracy in a real kitchen. Keep synthetic and real results in separate tables, and leave real webcam testing to `live_check.py`.
