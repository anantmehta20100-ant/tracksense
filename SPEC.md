# TrackSense rebuild spec

Read this file and TEST_DATA.md fully before writing code. The owner is away. Do not stop to ask questions.

## What it is

A real time computer vision app for allergy households. A fixed top down webcam watches a kitchen counter, detects cutlery and dishes, gives each object a stable identity, detects when objects touch, and spreads contamination along those contacts. The user marks one object as the allergen source. Anything that touches it, or later touches something already contaminated, turns contaminated. No physical tags on objects by default.

It is a prototype and an aid. The UI and README must say it cannot confirm that food or an object is safe. Use the label "No contact seen", never "Safe".

## Setup

1. Windows laptop, NVIDIA RTX 5060 Laptop GPU (8 GB VRAM), 32 GB RAM. The GPU needs a PyTorch build for CUDA 12.8 or newer.
2. Python 3.12 in a virtual environment.
3. Ultralytics YOLO (current stable release), OpenCV, ByteTrack or BoT SORT, Flask, React, Tailwind.
4. No paid services or paid GPUs.

## Repo

1. The GitHub repo already exists. Use the git remote of the current folder. Do not create a repo or change its visibility.
2. Work on a branch called `rebuild`. Never force push and never touch the main branch.
3. Commit after every stage and push the branch. If pushing fails, keep committing locally and log it in QUESTIONS.md.
4. Never commit datasets, videos, `.env` or large weights. Set up `.gitignore` first.

## Old work in the repo

The repo already contains a previous attempt. Do this before anything else:

1. If there are uncommitted changes, commit them on the `rebuild` branch first so nothing is lost.
2. Move everything old into `archive/` using `git mv`, keeping its structure. Move untracked files such as old weights there too, and keep them out of git. Leave `.git`, `.env`, SPEC.md and TEST_DATA.md where they are. Delete nothing.
3. Commit this move on its own, before writing any new code.
4. Read the archive for reference and write ARCHIVE_NOTES.md: what was built, what worked, what failed, and lessons for this rebuild.
5. After that, `archive/` is read only. Do not edit, import, run, copy or extend its code, weights, datasets or configs. Write every new file from scratch outside it.
6. Exclude `archive/` from tests, linting, builds and Python paths. The new app must work if `archive/` is removed.
7. Treat old results as claims to check, not facts. Do not carry old numbers into RESULTS.md.

## Rules while the owner is away

1. In doubt, pick the most reasonable option, continue, and log it in DECISIONS.md with the reason and what was rejected.
2. If something truly needs the owner, put it in QUESTIONS.md, work around it, and build everything that does not depend on it.
3. Never delete or change anything outside this folder. Never spend money, create accounts, or accept terms for the owner.
4. Keep total downloads under 40 GB and check free disk space first.
5. Keep code stripped down with minimal comments.
6. Report real numbers only. If something partly works or fails, say so.

## Stages

Verify each stage before starting the next.

### 1. Environment
Virtual environment, CUDA PyTorch, and a script proving a tensor operation and a YOLO inference run on the GPU.

### 2. Test data
Build everything in TEST_DATA.md, including the synthetic scene generator and its ground truth. All later stages depend on it.

### 3. Detection
Measure a pretrained COCO YOLO baseline, then fine tune on fork, knife, spoon, bowl, cup and plate. Compare both on the same held out images. COCO has no plate class, so report plate separately. Record mAP50 and mAP50 to 95 per class.

### 4. Identity
Add tracking with stable IDs and count identity switches on the synthetic identical fork clips. This is the riskiest part. Try fixes in this order and record every attempt:
1. Tracker tuning
2. Holding IDs in place while a hand covers an object, using hand detection plus position and motion limits
3. Appearance features (ReID), which may add little for truly identical objects

Target: at most 1 switch per 10 occlusions. If it is missed, add an optional colour marker mode, report the real number, and continue. When identity is ambiguous, the app must mark both objects as uncertain and never guess silently.

### 5. Contact detection
Decide "A touched B at time t" from mask or box overlap and proximity over several frames, with debouncing. A top down 2D view cannot tell touching from hovering above, so give each contact a confidence and state this limit in the README. Add a GRU only if the simple method scores below 0.85 F1 on synthetic clips, and keep it only if it measurably helps.

### 6. Contamination graph
Mark a source and spread state along contacts in time order. Contacts that happened before an object was contaminated must not spread anything. Keep the full history so every contaminated object can explain its chain. Include a toggle for hands carrying contamination. Unit test long chains, ordering, resets, uncertain identity and the hands toggle.

### 7. Backend
Flask API that streams annotated video and exposes object states, events, set source, and reset. Input can be a webcam or a video file. Find the webcam automatically and let the UI change it.

### 8. Frontend
React function components with hooks, Tailwind only. Live feed with outlined objects, click an object to mark the source, reset, camera or file selector, hands toggle, and an event log showing the chain. Show state with text as well as colour. Include loading, empty, and camera missing states.

Design: background #F5F2EB, text #0D0D0D, accent #C8502A. DM Serif Display headings, DM Sans body, JetBrains Mono labels. Avoid gradients, drop shadows, rounded corners, emojis, em dashes, icon packs, glass effects, neon or pastel colours, bento grids, rows of feature cards and hover animations.

### 9. Finish
One command (`run.ps1`) starts everything. Write the README. Run the full app on the synthetic contact chain clip and take a screenshot of the UI showing the result. Add `live_check.py`, which guides the owner through a short webcam test later.

## Done

1. `run.ps1` starts the app, and the synthetic chain clip runs end to end through it on the GPU.
2. The chain clip with plate A as source ends with plate A, fork, bowl and plate B contaminated, and the spoon and cup not contaminated.
3. All tests pass.
4. RESULTS.md has baseline and fine tuned mAP, identity switches per attempt, contact precision, recall and F1, and frames per second. Synthetic and real footage are reported separately.
5. DECISIONS.md, QUESTIONS.md and README.md are current. SUMMARY.md says what works, what does not, and what to do next.
6. SUMMARY.md states that accuracy on the owner's real kitchen is untested until `live_check.py` is run.
7. ARCHIVE_NOTES.md exists, and nothing outside `archive/` imports or loads anything from it.

A missed accuracy target does not block completion if every listed fix was tried and the real number is reported. A broken app or failing test does.
