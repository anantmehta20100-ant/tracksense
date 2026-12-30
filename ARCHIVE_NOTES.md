# Archive notes

What the previous attempt in `archive/` contained, read for reference only. Nothing in it was run, imported or copied. "Worked" means the code or a recorded result supports it, not that it was re-tested. Paths are relative to `archive/`.

## What was built

1. An 8 class YOLO detector (nut butter jar, nuts, hand, cutlery, board, plate, bowl, bread). Fork, knife and spoon were merged into one `cutlery` class. There was no cup.
2. A greedy IoU tracker (`vision/tracker.py`) and two contact detectors based on box distance.
3. Three separate risk systems: a Random Forest on engineered contact features (`pipeline/risk_engine.py`), a contamination memory keyed by class name (`pipeline/contamination.py`), and an older GRU (`pipeline/risk_state.py`).
4. A Flask backend with a plain JavaScript dashboard, camera and phone pages, an emergency page, and an older Streamlit dashboard.
5. A scripted mock detection source with five scenarios. The main demo ran on this, not on video.

## What worked

1. Debounced contacts: 5 near frames to start, 3 far frames to end, one event per interaction. Tested on hand made boxes only.
2. Chains stored as ordered object IDs with readable text.
3. Choosing the direction of spread from contamination state, not from geometry.
4. Checking class names when a checkpoint loads, so wrong weights fail loudly.
5. Injectable capture and detector, so the live loop could be tested without a camera.
6. Limits stated in the UI itself.

## What failed

1. **Identity was lost under a hand.** Matching needed IoU of 0.3 with the last box, with no motion model, and tracks were deleted after 10 missed frames (`vision/tracker.py:68-103`). Class was ignored and overwritten, so a hand could take over a fork's ID.
2. **Contacts were applied when they ended, not when they started** (`vision/contact_tracker.py:146-161`). A bowl resting on a contaminated plate stayed clean, and overlapping contacts could spread in the wrong order.
3. **Contacts were dropped** if either track had been deleted by the time they ended (`vision/contact_tracker.py:172-174`).
4. **Hidden objects caused ghost contacts**, because their frozen boxes stayed in the pair test.
5. **State was keyed by class name** in the camera path, so two plates shared one state and plate to plate spread was impossible.
6. **Drawing code changed the decision.** Boxes enlarged by 8% for display were then used to decide contamination (`backend/app.py:128-133`).
7. **Two risk systems ran on the same frame** and could disagree.
8. **Learned risk without real labels.** The Random Forest and GRU could only relearn the rules of their own generators.
9. **Training images held one object each**, so detecting two objects together was never shown on real photos.
10. **Invented timestamps.** Live time was frame number divided by 30, whatever the real speed.
11. **A fresh clone could not start**, because the Random Forest file was ignored by git and loaded at startup.
12. **Unsafe wording** such as "clean" and "no contamination detected".

## Old claims, checked

| Claim | Evidence in the repo |
|---|---|
| YOLO mAP50 94.6%, mAP50 to 95 80.1% | None. The named weights are missing. The checkpoint that is present stores mAP50 0.812 and mAP50 to 95 0.581, with only 4 epochs logged |
| Random Forest accuracy 82%, AUC 0.94 | None saved. Metadata has validation macro F1 0.728. All synthetic |
| 59 or 81 tests passing | No log. The two documents disagree |
| Flagship chain works | Mock detections only |
| Live camera performance | Never measured |
| Identity switches, contact precision and recall | Never measured |

None of these numbers are used in RESULTS.md.

A separate branch, `claude/tender-volta-pz3s0z`, also holds earlier work. It was not merged or used.

## Lessons for the rebuild

1. Key everything by persistent object ID. Test with two plates and two forks from the start.
2. Keep hidden objects in memory with an explicit hidden state. Never match a dish to a hand.
3. Apply a contact when it is confirmed, using its start time, and keep it active until it ends.
4. Use one contamination state, computed by a plain graph, for the API, the overlay and the UI.
5. Measure contact with masks, not boxes, and scale thresholds to frame size.
6. Use real capture time for webcams and the file's own rate for videos.
7. Every end to end test needs objects that must stay uncontaminated.
8. Split data by source image before making synthetic scenes.
9. Measure identity and contact on rendered video through the real detector, not on hand made boxes.
10. Save the evidence for every reported number.
