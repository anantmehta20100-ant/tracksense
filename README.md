# TrackSense

A fixed camera looks straight down at a kitchen counter. TrackSense follows cutlery and dishes, notices when they touch, and shows where an allergen may have spread from an item you mark as the source.

> **TrackSense is a prototype and an aid. It cannot confirm that food or an object is safe.**
> "No contact seen" means only that the camera did not see a contact.

![The app after the synthetic contact chain clip](docs/chain.png)

## Start

You need Windows, Python 3.12, Node.js 22.12 or newer, and an NVIDIA GPU with a current driver. It also runs on the CPU, slowly.

```powershell
.\run.ps1 -Demo
```

This installs everything on first use, renders a demo clip and opens http://127.0.0.1:5000. Click the left plate to mark it as the source, then press Play.

| Command | What it does |
| --- | --- |
| `.\run.ps1` | Starts with the first webcam |
| `.\run.ps1 -File name.mp4` | Opens a video from the `videos` folder |
| `.\run.ps1 -Test` | Runs the tests |
| `.\run.ps1 -SetupOnly` | Installs and checks the GPU, then stops |

If Windows blocks the script, run it once like this:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1 -Demo
```

Next, test it with your own webcam. Start `.\run.ps1`, then in a second window:

```powershell
.venv\Scripts\python live_check.py
```

## Using it

1. Fix the camera straight above the counter. Include the whole work area.
2. Put the items down and wait until each one has an outline.
3. Click the item that holds the allergen, or use "Mark as source" in the list.
4. Work as normal. Every contact, spread and doubt appears in the event log. Select an item to see how the contamination reached it.
5. "Hands carry contamination" also spreads it through hands. It is off at the start.
6. Reset clears the sources and states.

| Label | Meaning |
| --- | --- |
| Allergen source | You marked it |
| Contaminated | It touched a contaminated item, directly or through others |
| Possibly contaminated | It may be a contaminated item, or have touched one. The app lost track of which is which |
| No contact seen | No contact was seen. This is not a statement about safety |
| Identity uncertain | Look alike items were hidden together and can no longer be told apart |

## Limits

- **Touching and hovering look the same from above.** The camera cannot see height. An item held just over another counts as a contact. Each contact has a confidence, which is a score and not a probability.
- **What the camera cannot see, it cannot report.** A contact that a hand or arm hides the whole time, crumbs, splashes, drips, shared oil and food itself are not tracked.
- **Only fork, knife, spoon, bowl, cup and plate are known.** Pans, boards, glasses, bags and cloths are not.
- **Accuracy in a real kitchen is untested** until you run `live_check.py`. [RESULTS.md](RESULTS.md) has photo and synthetic numbers.
- Touches shorter than 0.2 seconds are ignored.
- **Names can be wrong.** A bowl may be called a plate. The outline and the state still follow the item.
- Very quick moves at a low frame rate can break an ID. Watch the number of frames per second in the header.
- Contacts from before you marked a source are not counted, unless the items are still touching.
- Moving the camera breaks the tracking. Press Reset and mark the source again.

## How it works

`frame -> YOLO segmentation -> identity -> contact -> contamination graph -> Flask -> React`

| File | Job |
| --- | --- |
| `tracksense/detect.py` | Finds items and hands, with outlines |
| `tracksense/identity.py` | Keeps IDs stable, also when a hand covers or moves an item |
| `tracksense/contact.py` | Decides when two outlines touch for long enough |
| `tracksense/graph.py` | Spreads contamination along contacts in time order |
| `tracksense/engine.py`, `server.py`, `video.py` | Runs the video loop and the local web server |
| `frontend/` | The interface |

## Repeat the measurements

```powershell
.venv\Scripts\python scripts\get_data.py            # photos and labels, about 5 GB
.venv\Scripts\python make_scenes.py                 # 55 synthetic clips
.venv\Scripts\python make_scenes.py --round 2       # 35 more for the second test
.venv\Scripts\python make_scenes.py --round 3       # 35 more for the final test
.venv\Scripts\python make_scenes.py --stills 1000   # synthetic training stills
.venv\Scripts\python scripts\train.py               # saves weights/finetuned.pt, the app keeps its own model
.venv\Scripts\python scripts\eval_detection.py baseline=weights/yolo26n-seg.pt finetuned=weights/tracksense-seg.pt
.venv\Scripts\python scripts\cache_detections.py
.venv\Scripts\python scripts\eval_identity.py
.venv\Scripts\python scripts\eval_contact.py
.venv\Scripts\python scripts\stress_identity.py
.venv\Scripts\python scripts\bench_fps.py
.venv\Scripts\python scripts\make_results.py
```

## More

[RESULTS.md](RESULTS.md) · [SUMMARY.md](SUMMARY.md) · [DECISIONS.md](DECISIONS.md) · [QUESTIONS.md](QUESTIONS.md) · [DATA_LICENSES.md](DATA_LICENSES.md) · [ARCHIVE_NOTES.md](ARCHIVE_NOTES.md)

`archive/` holds an earlier attempt. Nothing uses it and it can be deleted.
