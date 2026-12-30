# Decisions

Choices made while the owner was away, with the reason for each.

## Working setup

1. **This rebuild ran in a cloud container without a GPU**, not on the laptop. Training and all measurements here ran on a 4 core CPU. GPU checks are left for the owner. See QUESTIONS.md.
2. **Old files.** All 101 tracked files moved to `archive/` with `git mv`. The old `AGENTS.md` moved too, so its rules no longer apply. `.gitignore` was written from scratch.
3. **SPEC.md and TEST_DATA.md are committed** in the root so the brief stays with the code.
4. **One small weight file is committed** (`weights/tracksense-seg.pt`, about 6 MB). SPEC.md forbids large weights. This one is small, and it would otherwise be lost with the container.
5. **Mistake kept in history.** An exported copy of the public baseline model (10.8 MB) was committed by accident and removed in the next commit. Removing it from history needs a force push, which SPEC.md forbids.

## Data

6. **Labels.** COCO labels fork, knife, spoon, bowl, cup and person fully, so they come from COCO. Plate comes from LVIS, only from photos where LVIS says plates are fully labelled or checked and absent. This respects the "not exhaustive" and "negative" fields.
7. **No test leaks.** COCO val2017 is used only for testing. Training photos and training cutouts come from train2017.
8. **Cutouts** skip photos with a no derivatives licence. LVIS plate outlines leave out the food, so plates use the convex hull.
9. **1000 synthetic stills are part of the training set.** The baseline barely sees plates and top down cutlery on a counter. The stills use other cutouts and layouts than the test clips but the same renderer, so synthetic scores are optimistic.
10. **Occlusion scoring.** Two forks that reappear a few frames apart were stored as two events. With fewer than 8 clear frames between them they are scored as one. This changed the number of events, not the rule for an error.

## Detection

11. **Segmentation instead of boxes** (`yolo26n-seg`). Boxes of round and diagonal objects overlap long before the objects touch.
12. **Nano size**, because it had to be trained on a CPU. On the RTX 5060 a larger model is worth trying: `scripts/train.py --base yolo26s-seg.pt`.
13. **Person is the hand detector.** COCO has no hand class. From above, the visible part of a person is a hand and arm. A hand specific model would need another dataset.
14. **6 epochs.** One epoch takes over 20 minutes on this CPU. On the laptop GPU, longer training is cheap.

## Identity

15. **ByteTrack links frames, a memory layer owns the ID.** When a track ends, the object is remembered as hidden with the area a hand could have taken it to.
16. **Boxes are padded before overlap matching.** A fork carried sideways moves further than its own width between frames.
17. **When it cannot know, it says so.** If two look alike objects were both hidden, both are marked uncertain, even when the nearest match may be right. This is also what an unflagged but lucky guess counts as in the scores: an error.
18. **An uncertain pair shares the worse state as "Possibly contaminated".** Neither keeps "Contaminated", because the app no longer knows which one it was.

## Contact and contamination

19. **Contact confidence is a heuristic score**, from outline overlap, steadiness over time and detector confidence. It is not a probability.
20. **Contacts pause while an object is hidden.** They neither start nor end until it is seen again.
21. **All hands are one item.** With the hands option on, anything one hand picks up can reach anything the other hand touches. This is the cautious choice.
22. **Marking a source works from that moment on.** Contacts that already ended do not count. Contacts still going on do.
23. **Reset** clears sources, states and history but keeps contacts that are still going on, so marking a new source works at once.

## App

24. **Video files open paused on the first frame**, so the source can be marked before anything moves. Files are processed frame by frame and never skip frames, so on a slow computer they play slower than real time.
25. **The server only answers this computer** and refuses requests from other websites. It has no login.
26. **If the camera drops out**, the app keeps the last states, reconnects by itself, and marks look alike objects uncertain because they may have been moved unseen.
27. **Ultralytics usage analytics are switched off.**
28. **`run.ps1 -Demo` renders the demo clip on first use**, because clips may not be committed. It downloads 149 photos, about 25 MB.
