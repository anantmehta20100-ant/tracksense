# Results

Written by `scripts/make_results.py` from the files in `results/`. Every number was measured in this rebuild. See the last section of part 2 for how tuning and testing were kept apart.

**None of these numbers were measured in a real kitchen.** That needs `live_check.py`.

# Part 1: real footage and photos

## Detection on real photos

COCO val2017, 4809 photos. Neither model was trained on them.

LVIS labels. A class is scored only on photos where LVIS checked it.

| Class | Objects | Baseline mAP50 | Fine tuned mAP50 | Baseline mAP50-95 | Fine tuned mAP50-95 |
| --- | --- | --- | --- | --- | --- |
| bowl | 253 | 0.679 | 0.512 | 0.536 | 0.403 |
| cup | 310 | 0.579 | 0.498 | 0.393 | 0.328 |
| fork | 157 | 0.393 | 0.333 | 0.266 | 0.220 |
| knife | 202 | 0.250 | 0.188 | 0.162 | 0.116 |
| plate | 292 | no such class | 0.598 | no such class | 0.452 |
| spoon | 116 | 0.356 | 0.241 | 0.188 | 0.130 |
| mean of 5 shared classes |  | 0.451 | 0.355 | 0.309 | 0.239 |

**Fine tuning lowered mAP50 for 5 of 5 shared classes here: bowl, cup, fork, knife, spoon.**

COCO labels. Complete labels, but COCO has no plate class.

| Class | Objects | Baseline mAP50 | Fine tuned mAP50 | Baseline mAP50-95 | Fine tuned mAP50-95 |
| --- | --- | --- | --- | --- | --- |
| fork | 215 | 0.421 | 0.250 | 0.278 | 0.176 |
| knife | 322 | 0.183 | 0.055 | 0.111 | 0.034 |
| spoon | 248 | 0.199 | 0.089 | 0.120 | 0.049 |
| bowl | 618 | 0.544 | 0.346 | 0.400 | 0.265 |
| cup | 888 | 0.491 | 0.361 | 0.351 | 0.256 |
| mean of 5 shared classes |  | 0.368 | 0.220 | 0.252 | 0.156 |

**Fine tuning lowered mAP50 for 5 of 5 shared classes here: fork, knife, spoon, bowl, cup.**

## Identity, contact and contamination on real video

Not measured. There is no recording and no webcam here. Run `live_check.py`.

# Part 2: synthetic clips

Rendered from photo cutouts. They test the logic, not real kitchen accuracy. The detector was partly trained on stills from the same renderer, with other cutouts, so these scores are optimistic.

## Detection on synthetic frames

| Class | Objects | Baseline mAP50 | Fine tuned mAP50 | Baseline mAP50-95 | Fine tuned mAP50-95 |
| --- | --- | --- | --- | --- | --- |
| fork | 938 | 0.688 | 0.967 | 0.528 | 0.782 |
| knife | 97 | 0.367 | 0.884 | 0.304 | 0.684 |
| spoon | 468 | 0.908 | 0.878 | 0.786 | 0.739 |
| bowl | 460 | 0.409 | 0.884 | 0.388 | 0.840 |
| cup | 488 | 0.514 | 0.999 | 0.482 | 0.925 |
| plate | 879 | no such class | 0.988 | no such class | 0.979 |
| mean of 5 shared classes |  | 0.577 | 0.922 | 0.498 | 0.794 |

**Fine tuning lowered mAP50 for 1 of 5 shared classes here: spoon.**

## Identity with two identical forks

| App as shipped, final set | Per 10 occlusions |
| --- | --- |
| ID switches without a warning | 0.2 |
| ID changes, warned or not, where one fork stayed in view | 0.2 |
| All ID changes, warned or not | 2.6 |

The target of at most 1 switch per 10 occlusions is **met under the scoring rule in TEST_DATA.md**: when both forks were hidden, no camera can know which is which, and marking both as uncertain is the correct output. The last row shows what remains if that rule is ignored. After such a warning the app may have the two forks the wrong way round.

50 occlusions in 10 clips. In 27 of them both forks were hidden.

| Attempt | Settings tried | All ID changes, warned or not | ID switches without warning | Switches per 10 | No warning when both were hidden | All errors per 10 | ID kept, no warning | Needless warning | ID changed, with warning |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0a ByteTrack defaults | 1 | 49 | 49 | 9.8 | 27 of 27 | 9.8 | 1 of 23 | 0 | 0 |
| 0b BoT-SORT defaults | 1 | 49 | 49 | 9.8 | 27 of 27 | 9.8 | 1 of 23 | 0 | 0 |
| 1a ByteTrack tuned | 18 | 45 | 46 | 9.2 | 27 of 27 | 9.4 | 4 of 23 | 0 | 0 |
| 1b BoT-SORT tuned | 18 | 45 | 45 | 9.0 | 27 of 27 | 9.2 | 4 of 23 | 0 | 0 |
| 2 Hand aware hold | 65 | 13 | 1 | 0.2 | 0 of 27 | 0.2 | 20 of 23 | 2 | 1 |
| 3a BoT-SORT with ReID network | 36 | 48 | 48 | 9.6 | 27 of 27 | 10.0 | 0 of 23 | 0 | 0 |
| 3b Hand aware hold with ReID network | 3 | 13 | 1 | 0.2 | 0 of 27 | 0.2 | 20 of 23 | 2 | 1 |
| 3c BoT-SORT with colour histogram | 36 | 48 | 48 | 9.6 | 27 of 27 | 10.0 | 0 of 23 | 0 | 0 |
| 3d Hand aware hold with colour histogram | 3 | 11 | 1 | 0.2 | 0 of 27 | 0.2 | 20 of 23 | 2 | 1 |
| App as shipped | 1 | 13 | 1 | 0.2 | 0 of 27 | 0.2 | 20 of 23 | 2 | 1 |

- The last three columns cover the occlusions where only one fork was hidden.
- An ID switch means a fork came back with another ID, or none, and no warning named it. Switches outside occlusions count too, and so does a fork that gets its first ID late.
- All errors adds the cases where both forks were hidden and the app did not warn about both, even if the IDs were right by luck.
- Plain trackers cannot warn, so every case with both forks hidden counts against them. The column "ID kept" is the fair comparison.
- The ReID network is a pretrained YOLO26n classifier, used the way Ultralytics documents it. It was not trained on forks.

### Random scripted scenes

One or two hands cover two identical forks, move them and carry them out of the picture, at random. Scripted boxes stand in for the detector, so this tests only the logic. The seeds from 1000000 on were not used while building the app.

| Scenes | Count | Source shown as clean, no warning | Source lost | Forks marked uncertain | All correct | Forks touched each other | Not usable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| one hand | 1000 | 0 | 0 | 175 | 824 | 1 | 0 |
| two hands | 1000 | 0 | 0 | 418 | 578 | 1 | 3 |
| one hand, 5% of detections missing | 1000 | 0 | 0 | 257 | 742 | 1 | 0 |

## Contact and contamination outcome

Through the full pipeline from pixels, with the source marked by the script. Contacts between a hand and an item are not scored, because the clips do not say whether an arm above an item touches it. The hands option is covered by unit tests only.

### Final set

| Group | Clips | True contacts | Correct | False | Missed | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| moving | 5 | 0 | 0 | 0 | 0 | - | - | - |
| contact_chain | 10 | 30 | 30 | 0 | 0 | 1.0 | 1.0 | 1.0 |
| near_miss | 5 | 0 | 0 | 0 | 0 | - | - | - |
| wrong_order | 5 | 10 | 10 | 0 | 0 | 1.0 | 1.0 | 1.0 |
| **all** | 25 | 40 | 40 | 0 | 0 | 1.0 | 1.0 | 1.0 |

Final states fully correct in 15 of 15 clips that have a source.

| Final state of each item | Count |
| --- | --- |
| Contaminated, but shown as "No contact seen" (the worst error) | 0 of 50 |
| Contaminated, but lost | 0 of 50 |
| Contaminated, shown only as "Possibly contaminated" | 0 of 50 |
| Not contaminated, but marked | 0 of 40 |

A GRU was to be added only below F1 0.85. F1 is 1.0, so none was added.

## How tuning and testing were kept apart

All settings were chosen on the tuning clips. Each set of new clips was scored once with frozen code before anything was changed again.

| Run | Code | Clips | Contact F1 | Outcomes right | Contaminated but shown clean | ID switches without warning | All ID changes | Occlusions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Round 1 | a48fa5c | 27 | 1.0 | 5 of 7 | 0 | 0 | not counted | 50 |
| Round 2 | d1cb29f | 35 | 1.0 | 14 of 15 | 0 | 0 | 15 | 50 |
| Round 1 clips, code as shipped | shipped | 27 | 1.0 | 7 of 7 | 0 | 0 | 6 | 50 |
| Round 2 clips, code as shipped | shipped | 35 | 0.976 | 15 of 15 | 0 | 1 | 16 | 50 |
| **Final set** | shipped | 35 | 1.0 | 15 of 15 | 0 | 1 | 13 | 50 |

- After round 1: In two clips a fork and a plate ended only as possibly contaminated. Two rules were added to the tracker.

- After round 2: One clip ended too cautiously, which was accepted. Three reviews with scripted scenes then found cases where a contaminated item ended with no contact seen. The tracker was reworked after each.

- Before round 1 its clips had also been scored with perfect outlines made from the ground truth, while rules were still being changed. So round 1 was not fully blind.
- Rounds 1 and 2 used an OpenVINO copy of the detector for speed. All other rows use the same PyTorch model as the app.

- The final set was scored once, with the code of commit `b7c0aca`.

- All rounds use the same photo cutouts in new layouts, so none of them tests unseen kinds of dishes.

# Part 3: speed

Full pipeline from decoding to the drawn frame, on a synthetic 1280x720 clip.

| Device | Frame | Frames per second | 95th percentile ms | Detect ms | Track and contact ms | Draw and encode ms |
| --- | --- | --- | --- | --- | --- | --- |
| CPU | 1280x720 | 20.7 | 60.9 | 31.8 | 3.0 | 9.0 |

**Speed on the RTX 5060 is not measured.** This rebuild had no GPU. On the laptop, run `scripts/bench_fps.py` and then `scripts/make_results.py`.
