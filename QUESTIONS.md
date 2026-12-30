# Questions and things only the owner can do

Nothing here stopped the work. Most important first.

1. **Run it on the RTX 5060.** The rebuild ran in a cloud container without a GPU, and the laptop could not be reached from there. SPEC.md asks for the chain clip to run on the GPU. That is the one item still open. On the laptop, in this folder:

   ```powershell
   .\run.ps1 -Demo
   ```

   The first lines must name the RTX 5060. Leave it open. In a second window, this plays the clip with plate A as the source, compares every final state with the truth and says whether a GPU was used:

   ```powershell
   .venv\Scripts\python scripts\check_chain.py
   ```

   Then record the real speed:

   ```powershell
   .venv\Scripts\python scripts\bench_fps.py
   .venv\Scripts\python scripts\make_results.py
   ```

2. **Test it with your webcam.** Accuracy in your kitchen is unknown until you do. Start `.\run.ps1`, then in a second window:

   ```powershell
   .venv\Scripts\python live_check.py
   ```

3. **`run.ps1` has not run on Windows.** It was tested with PowerShell 7 on Linux. The Windows parts (the `py` launcher, the CUDA 13.2 PyTorch download with CUDA 12.8 as fallback, the DirectShow webcam) are untested.
4. **EPIC-KITCHENS VISOR** was not used. Its host `data.bris.ac.uk` is blocked by the container network. It would have been a check on real hands and occlusion, for evaluation only.
5. **COM Kitchens** (top down cooking videos) is the closest public match to this camera angle. It is for academic research only and needs an application naming an institution and a principal investigator, so you could apply through school: https://www.nii.ac.jp/dsc/idr/en/rdata/COM_Kitchens/
6. **Roboflow kitchen datasets** need a free API key. Put `ROBOFLOW_API_KEY=...` in `.env` if you want them.
7. **Is this for commercial use?** The weights come from AGPL code and mostly non commercial photos. See DATA_LICENSES.md.
8. **Should "possible" be treated as contaminated?** The app shows it separately. For an allergy, treating it as contaminated is the cautious choice.
