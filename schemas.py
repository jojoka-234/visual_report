"""Pydantic models shared by the API and the pipeline.

A *Finding* is one localizable statement pulled from the report. A *SegResult* is that finding
once nnInteractive has segmented it: it carries the label id in the instance map plus the geometry
the frontend needs to highlight it and jump to it.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Finding(BaseModel):
    """One finding extracted from the report (before segmentation)."""

    id: str                      # stable key, e.g. "f1"; also the object name we ask the agent for
    sentence: str                # verbatim report sentence, shown in the frontend
    target: str                  # concise segmentation target for nnInteractive, e.g. "gallbladder"
    localizable: bool = True     # False for technique notes / pure negations -> not segmented
    source: str = "findings"     # which report section it came from (findings | impressions)
    skip_reason: str = ""        # if the filter dropped it, why (shown greyed in the UI); "" otherwise
    duplicate_of: str = ""       # if dropped as a duplicate, the id of the finding it restates (links
                                 # the duplicate sentence to that finding's segmentation in the UI)


class SegResult(BaseModel):
    """A finding after segmentation, with the geometry the frontend uses for hover-sync."""

    id: str
    sentence: str
    target: str
    label_value: int             # id of this object in instances.nii.gz (0 = background)
    color: str                   # hex, assigned per finding for a consistent overlay colour
    voxels: int
    bbox: list[int]              # [i0_min, i1_min, i2_min, i0_max, i1_max, i2_max] (voxel indices)
    centroid: list[float]        # [i0, i1, i2]
    best_slice: dict[str, int]   # {"axial": a, "coronal": c, "sagittal": s} = max-area slice per axis
    notes: str = ""              # agent's confidence / caveats for this object


class JobStatus(BaseModel):
    """Polling payload for GET /jobs/{id}."""

    job_id: str
    status: str = Field(description="queued | splitting | segmenting | done | error")
    message: str = ""
    label: str = ""                    # human label for the run list (demo title or uploaded filename)
    created: str = ""                  # ISO timestamp when the job was launched
    demo: str = ""                     # example id this run came from ("" for uploads); lets an example reuse it
    gt: dict[str, str] = {}            # GT cases only: {instance-label-value -> ground-truth sentence}
    findings: list[Finding] = []       # all extracted findings (incl. non-localizable), set after split
    results: list[SegResult] = []      # segmented findings, filled in as/after segmentation
    log: list[str] = []                # short progress lines for the UI
