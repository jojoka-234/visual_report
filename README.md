# Visual Report

**Ground every sentence of a radiology report in the CT.** A finding is words on a
page, not a place on the scan. Visual Report reads the report, segments each
localizable finding in 3D, and turns every sentence into a clickable region: click
a sentence and the viewer jumps the crosshair straight to that lesion.

![Visual Report: the report on the left, the CT with per-finding segmentations on the right](docs/screenshot.png)

## What it is

A small FastAPI backend and a [NiiVue](https://github.com/niivue/niivue) frontend:

1. **Split & filter.** An LLM splits the report into individual findings and marks
   which ones are actually localizable (pure negations, technique lines and
   non-anatomical statements are kept but not segmented).
2. **Segment.** Each localizable finding is sent, as a text prompt, to the
   [nnInteractive Agent](https://github.com/MIC-DKFZ/nnInteractive), which produces
   a 3D mask for it.
3. **Ground.** Every finding becomes a clickable sentence linked to its region.
   Hovering or clicking jumps the view to the lesion; a finding the agent could not
   place is flagged (so nothing is silently dropped). Toggle between the filled
   **mask** and a **bounding box** to read the anatomy underneath.

## Results

Evaluated on **41 CT-RATE** cases against **ReXGroundingCT** instance-mask ground
truth (lesion annotations, not TotalSegmentator labels).

| Stage | Metric | Value |
|---|---|---|
| Finding filtering | recall (localizable findings kept) | **0.98** |
| Grounding | GT findings localized (detection recall) | **55%** (52 / 95) |
| Grounding | mean Dice, all GT findings (missed = 0) | 0.15 |
| Grounding | mean Dice, localized findings | 0.29 |
| Focal lesions | localized | 48% (29 / 61) |
| Focal lesions | mean Dice, localized | **0.39** (up to 0.87 on the best case) |

**Where it stands:** an early proof of concept, not reliable yet. Nearly half of
findings are missed, and diffuse or bilateral disease (e.g. effusions) tends to
over-segment, which pulls Dice down. Focal lesions are where the grounding is
tightest. Treat the output as a navigation aid, not a measurement.

## Run locally

**Prerequisites**

- Python 3.11 and a CUDA GPU (nnInteractive runs on the GPU).
- The [nnInteractive Agent](https://github.com/MIC-DKFZ/nnInteractive) installed in
  your environment (it pulls in PyTorch and nnInteractive, and downloads the model
  weights on first use).
- The Claude Agent SDK logged in through Claude Code — the report splitter calls it
  for a single tool-less LLM request, so no API key is needed.

**Install**

```bash
# 1) the segmentation runtime (see the nnInteractive Agent repo for extras/weights)
pip install -e /path/to/nninteractive-agent

# 2) backend dependencies
pip install fastapi uvicorn pydantic numpy scipy nibabel python-multipart claude-agent-sdk
```

**Run**

```bash
python app.py            # serves http://localhost:8000  (override with HOST / PORT)
```

Open the page, choose a CT volume (`.nii.gz`) and its report (`.txt` or `.json`),
and click **Analyze**. The report is split, each localizable finding is segmented,
and the regions stream into the viewer as they are ready.

> The example cases from the hosted demo are **not** included in this repository
> (no image data is committed) — bring your own CT and report.

## Repository

Backend (`app.py`, `segmentation.py`, `report_split.py`, `boxes.py`, `schemas.py`),
the viewer (`frontend/`), and the evaluation scripts (`eval_e2e.py`,
`eval_filter.py`, `validate.py`, `analyze_e2e.py`). Cached runs, example cases and
any image volumes are intentionally left out of version control.

## License and citation

The code is licensed under Apache-2.0 (see [LICENSE](LICENSE)). The nnInteractive
model weights that local inference downloads are licensed under CC BY-NC-SA 4.0
(non-commercial). The vendored web libraries keep their own licenses
(`frontend/vendor/`).

If you use this, please cite the report and nnInteractive:

> Isensee, F., Ulrich Harsy, C., Rokuss, M., Hamm, B., Vollmuth, P., &
> Maier-Hein, K. H. (2026). nnInteractive Agent: General-Purpose AI Agents as 3D
> Image Annotators. https://arxiv.org/abs/2610.31080

> Isensee, F.\*, Rokuss, M.\*, Krämer, L.\*, Dinkelacker, S., Ravindran, A.,
> Stritzke, F., Hamm, B., Wald, T., Langenberg, M., Ulrich, C., Deissler, J.,
> Floca, R., & Maier-Hein, K. (2025). nnInteractive: Redefining 3D Promptable
> Segmentation. https://arxiv.org/abs/2503.08373
