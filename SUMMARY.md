# Summary

TrackSense was rebuilt from scratch and works end to end on synthetic clips, on a CPU. **It has never run on your RTX 5060, on Windows, with a webcam, or on real video.** Accuracy in your real kitchen is untested until you run `live_check.py`.

It is a prototype and an aid. It cannot confirm that food or an object is safe.

## What works

All numbers are in [RESULTS.md](RESULTS.md).

- **The demo clip.** Started by `run.ps1`, played in the browser. With plate A as the source, plate A, the fork, the bowl and plate B ended contaminated. The spoon and the cup did not. See `docs/chain.png`.
- **Contacts.** On 25 new synthetic clips it found all 40 contacts and invented none.
- **Order.** Contacts from before an item was contaminated do not spread anything.
- **Identity.** With two identical forks and a hand over them, it never mixed them up without a warning in 50 occlusions. Standard trackers did so 40 to 49 times.
- **Interface.** Live video with outlines, click to mark a source, reset, camera and file choice, hands toggle, event log and chain of contact.

## What does not work, or is not known

1. **The GPU run is missing.** SPEC.md asks for the demo clip to run on the GPU. The machine used here had none.
2. **`run.ps1` was only tested with PowerShell on Linux**, not on Windows.
3. **The trained detector is worse than the original model on real photos** for all five classes both know. Knives and spoons are weak. It was trained for only 6 epochs on a CPU. It adds plates, which the original does not know, and it is better on the synthetic scenes.
4. **The perfect contact scores will not hold in a real kitchen.** The clips are simple cutouts on flat backgrounds, and the detector was trained on pictures from the same generator.
5. **Bowls are sometimes called plates.** In the demo clip the bowl shows as "Plate 3". Contamination still follows it correctly.
6. **When both identical forks are hidden, their IDs may come back swapped.** The app then marks both as uncertain. It cannot know better.
7. **It warns more than needed.** Some warnings come up although nothing was mixed up. In 1 of 15 new clips the fork and a plate ended as "Possibly contaminated" instead of "Contaminated".
8. **It cannot tell touching from hovering**, and it does not see crumbs, splashes, shared oil or anything under a hand.
9. **No real hand footage was used for testing.** The VISOR download was blocked here.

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

3. Train a larger model for longer on the GPU. This is the most useful improvement. README.md has the steps to repeat the measurements after it:

   ```powershell
   .venv\Scripts\python scripts\train.py --base yolo26s-seg.pt --epochs 60
   ```

4. Read [QUESTIONS.md](QUESTIONS.md) for the open points.
