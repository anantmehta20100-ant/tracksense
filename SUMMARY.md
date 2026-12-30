# Summary

TrackSense was rebuilt from scratch and works end to end on synthetic clips, on a CPU. **It has never run on your RTX 5060, on Windows, with a webcam, or on real video.** Accuracy in your real kitchen is untested until you run `live_check.py`.

It is a prototype and an aid. It cannot confirm that food or an object is safe.

## What works

All numbers are in [RESULTS.md](RESULTS.md). They come from 35 new synthetic clips that were scored once, after the code was frozen.

- **The demo clip.** Started by `run.ps1`, played in the browser. With plate A as the source, plate A, the fork, the bowl and plate B ended contaminated. The spoon and the cup did not. See `docs/chain.png`.
- **Contacts.** It found all 40 contacts and invented none. All 15 clips with a source ended in the right states.
- **Order.** Contacts from before an item was contaminated do not spread anything.
- **Identity.** Two identical forks, a hand over them 50 times. When only one fork was covered, it kept the right ID without a warning in 20 of 23 cases. Standard trackers managed 0 to 4. When both were covered, it always warned.
- **Speed.** 21 frames per second on this CPU.
- **Interface.** Live video with outlines, click to mark a source, reset, camera and file choice, hands toggle, event log and chain of contact.

## What does not work, or is not known

1. **The GPU run is missing.** SPEC.md asks for the demo clip to run on the GPU. The machine used here had none.
2. **`run.ps1` was only tested with PowerShell on Linux**, not on Windows.
3. **The trained detector is worse than the original model on real photos** for all five classes both know. Knives and spoons are weak. It was trained for only 6 epochs on a CPU. It adds plates, which the original does not know, and it is better on the synthetic scenes.
4. **The perfect contact scores will not hold in a real kitchen.** The clips are simple cutouts on flat backgrounds, and the detector was trained on pictures from the same generator. On an older set of clips the same code invented 2 contacts.
5. **It can still miss a contact and show "No contact seen".** This happens when a hand or arm hides the place of contact the whole time, or when an item is fully hidden in the hand as it touches something. It is the most important weakness. "Hands carry contamination" covers most of these cases, but it is off at the start and leads to more warnings.
6. **IDs still change.** In 13 of 50 cases the two forks came back with changed IDs. It warned every time. RESULTS.md also counts one switch without a warning. That was no mix up: one fork was recognised late and got its first ID after a second. The target of 1 switch in 10 is met only because TEST_DATA.md counts a warning as the correct answer when both forks were hidden.
7. **It warns more than needed.** Some items are marked uncertain although nothing was mixed up.
8. **Items can get the wrong name.** In the demo clip the bowl shows as "Plate 3". Contamination still follows it. If the detector keeps calling a fork a knife after a hand moved it, the link to its past can be lost.
9. **It cannot tell touching from hovering**, ignores touches shorter than 0.2 seconds, and does not see crumbs, splashes, shared oil or food.
10. **Spreading through hands is covered by unit tests only.** The clips do not say when a hand really touches something.
11. **No real hand footage was used for testing.** The VISOR download was blocked here.

## What to do next

1. Run the demo on the laptop and check that the first lines name the RTX 5060:

   ```powershell
   .\run.ps1 -Demo
   ```

   In a second window, this checks the result and says whether the GPU was used:

   ```powershell
   .venv\Scripts\python scripts\check_chain.py
   ```

2. Test it on your own counter. Start `.\run.ps1`, then in a second window:

   ```powershell
   .venv\Scripts\python live_check.py
   ```

3. Train a larger model for longer on the GPU. This is the most useful improvement. It needs the photos (about 5 GB) and the synthetic stills first:

   ```powershell
   .venv\Scripts\python scripts\get_data.py
   .venv\Scripts\python make_scenes.py --stills 1000
   .venv\Scripts\python scripts\train.py --base yolo26s-seg.pt --epochs 60
   ```

   The new model is saved next to the old one as `weights/finetuned.pt`. The app keeps using `weights/tracksense-seg.pt` until you replace it. README.md has the steps to measure it first.

4. Read [QUESTIONS.md](QUESTIONS.md) for the open points.
