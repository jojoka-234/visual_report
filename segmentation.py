"""Drive the nnInteractive Agent over one image for a list of findings, then extract geometry.

We reuse the shipped machinery rather than reinventing it:
- ``AgentWorkspace`` holds the loaded image, the ``instances`` label map and ``objects`` (id->name).
- ``AgentSession`` runs the agent in-process via the Claude Agent SDK, using the same tools and
  skill the web demo uses.

We ask the agent to segment every localizable finding as its own object, named with the finding id
(``f3`` ...). Afterwards we read ``ws.instances`` / ``ws.objects`` and compute, per object, the
bounding box, centroid and the max-area slice in each plane — everything the frontend needs to
highlight a sentence's region and jump to it.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import numpy as np

from schemas import Finding, SegResult

# Model/effort for the segmentation agent. Sonnet is the hackathon default (faster); switch to
# "opus" for the benchmark-quality loop. Overridable via env.
SEG_MODEL = os.environ.get("SEG_MODEL", "sonnet")
SEG_EFFORT = os.environ.get("SEG_EFFORT", "high")

# Hard cap on how many findings we actually segment in one job (demo speed: each target is a full
# agent sub-task). Extra localizable findings beyond this are shown but not segmented. Env-overridable.
MAX_SEG = int(os.environ.get("MAX_SEG", "12"))

# A small, distinct, colour-blind-friendly palette (hex) assigned per finding in order.
# Deliberately GREEN-FREE: green is reserved for the ground-truth overlay, so predictions never
# collide with it. (Removed the green/lime/teal/mint/olive entries of the original palette.)
_PALETTE = [
    "#e6194B", "#4363d8", "#f58231", "#911eb4", "#42d4f4",
    "#f032e6", "#fabed4", "#dcbeff", "#9A6324", "#fffac8",
    "#800000", "#ffd8b1", "#000075", "#a9a9a9", "#ffe119",
    "#ff6e40", "#6a5acd", "#d4006a", "#b8860b", "#5b8dff",
]


def _strip_claude_code_env() -> None:
    """A nested Claude Agent SDK run must not inherit this Claude Code session's variables."""
    for k in list(os.environ):
        if k == "CLAUDECODE" or k.startswith("CLAUDE_CODE_"):
            os.environ.pop(k, None)


def _build_prompt(localizable: list[Finding]) -> str:
    lines = "\n".join(f'- {f.id}: {f.target}' for f in localizable)
    return (
        "The chest-CT image is already loaded. Segment each of the following findings as its own "
        "separate object. Name each object with EXACTLY the given id (e.g. \"f3\"), nothing else.\n"
        "If a finding is diffuse or bilateral, segment the relevant organ(s). If a finding cannot "
        "be found or is not a segmentable structure, skip it (do not create an empty object).\n"
        "When finished, call `save`.\n\n"
        f"Findings to segment:\n{lines}"
    )


def _geometry(instances: np.ndarray, oid: int) -> dict:
    """Bounding box, centroid and per-plane max-area slice for one object id."""
    coords = np.argwhere(instances == oid)
    if coords.size == 0:
        return {}
    mins = coords.min(0)
    maxs = coords.max(0)
    centroid = coords.mean(0)
    mask = instances == oid
    best = {
        "axial": int(mask.sum(axis=(1, 2)).argmax()),     # axis 0
        "coronal": int(mask.sum(axis=(0, 2)).argmax()),   # axis 1
        "sagittal": int(mask.sum(axis=(0, 1)).argmax()),  # axis 2
    }
    return {
        "bbox": [int(mins[0]), int(mins[1]), int(mins[2]), int(maxs[0]), int(maxs[1]), int(maxs[2])],
        "centroid": [float(centroid[0]), float(centroid[1]), float(centroid[2])],
        "best_slice": best,
        "voxels": int(coords.shape[0]),
    }


async def segment(
    image_path: str,
    findings: list[Finding],
    workdir: str,
    progress_cb: Callable[[str], None] | None = None,
    result_cb: Callable[[SegResult], None] | None = None,
) -> tuple[list[SegResult], str]:
    """Segment all localizable findings. Returns (results, instances_path).

    Results stream: as the agent commits each object, we compute its geometry, rewrite the stable
    ``instances.nii.gz`` and call ``result_cb(seg)`` so the frontend can show that region before the
    whole job is done. The final return value is the complete list (a superset of what streamed).
    """
    from nninteractive_agent.core.workspace import AgentWorkspace
    from nninteractive_agent.web.agent_sdk import AgentSession, web_host_prompt

    _strip_claude_code_env()
    log = progress_cb or (lambda s: None)
    emit = result_cb or (lambda r: None)

    localizable = [f for f in findings if f.localizable]
    if not localizable:
        return [], ""

    # (b) Cap the number of segmented findings. Mark the overflow non-localizable in place so the
    # frontend shows them as plain (skipped) sentences and the progress count stays honest.
    if len(localizable) > MAX_SEG:
        for f in localizable[MAX_SEG:]:
            f.localizable = False
        log(f"capping segmentation at {MAX_SEG} findings "
            f"(skipping {len(localizable) - MAX_SEG} extra)")
        localizable = localizable[:MAX_SEG]

    ws = AgentWorkspace(workdir=workdir, python_mode="full")
    ws.load_image(image_path)
    log(f"image loaded: {image_path} shape={ws.image.shape}")

    # (a) Incremental results. We keep a stable instances.nii.gz in the workdir and grow it as
    # objects commit; app.py serves that same file to the viewer.
    stable_instances = Path(workdir) / "instances.nii.gz"
    by_id = {f.id: f for f in findings}
    results: list[SegResult] = []
    reported: set[int] = set()

    def _emit_new() -> None:
        """Turn any newly-committed objects into SegResults, persist the map, and stream them."""
        fresh = False
        for oid, obj in sorted(ws.objects.items()):
            if int(oid) in reported:
                continue
            geo = _geometry(ws.instances, int(oid))
            if not geo:  # not yet written into the label map; catch it on a later event
                continue
            name = str(obj.get("name", "")).strip()
            f = by_id.get(name) or Finding(id=name or f"obj{oid}", sentence="", target=name)
            res = SegResult(
                id=f.id, sentence=f.sentence, target=f.target,
                label_value=int(oid), color=_PALETTE[len(reported) % len(_PALETTE)],
                voxels=geo["voxels"], bbox=geo["bbox"], centroid=geo["centroid"],
                best_slice=geo["best_slice"], notes=str(obj.get("notes", "")),
            )
            reported.add(int(oid))
            results.append(res)
            emit(res)
            log(f"result ready: {res.id} ({res.target}) {res.voxels} vox")
            fresh = True
        if fresh:
            try:
                sr = ws.save()
                p = sr.data.get("path", "") if hasattr(sr, "data") else ""
                if p and Path(p) != stable_instances:
                    stable_instances.write_bytes(Path(p).read_bytes())
            except Exception as e:  # noqa: BLE001 - best-effort incremental save
                log(f"incremental save failed: {e}")

    def on_event(ev) -> None:
        if ev.kind == "tool_call":
            if ev.tool == "new_object":
                log(f"segmenting: {ev.args.get('name', '?')}")
            elif ev.tool in ("commit", "save"):
                log(f"{ev.tool}: {ev.args.get('name', '')}".rstrip())
                _emit_new()  # a freshly committed object -> stream it to the viewer
        elif ev.kind == "text" and ev.text.strip():
            log(f"agent: {ev.text.strip()[:200]}")
        elif ev.kind == "done":
            log(f"agent turn ended: {ev.text}")
        elif ev.kind == "error":
            log(f"agent error: {ev.text}")

    def _missing() -> list[Finding]:
        done = {str(o.get("name", "")).strip() for o in ws.objects.values()}
        return [f for f in localizable if f.id not in done]

    session = AgentSession(
        ws, on_event, model=SEG_MODEL, effort=SEG_EFFORT,
        host_prompt=web_host_prompt(ws.python_mode),
    )
    await session.start()
    try:
        await session.send(_build_prompt(localizable))
        # Completeness retries: the agent sometimes stops after some targets. Nudge it to finish
        # the rest, up to a few rounds. A finding it genuinely cannot find stays unsegmented.
        for _ in range(2):
            missing = _missing()
            if not missing:
                break
            log(f"still missing {len(missing)}: {', '.join(f.id for f in missing)} — nudging agent")
            lines = "\n".join(f"- {f.id}: {f.target}" for f in missing)
            await session.send(
                "You have not yet segmented these findings. Segment each remaining one as its own "
                "object, named EXACTLY its id. If one truly cannot be found in the image, say so "
                f"explicitly and move on. Then `save`.\n\n{lines}"
            )
    finally:
        await session.close()

    # Final pass: catch any object not already streamed (e.g. committed right before the agent
    # stopped) and persist the complete instance map.
    _emit_new()
    ws.close()
    log(f"done: {len(results)} objects segmented")
    return results, str(stable_instances if stable_instances.exists() else "")
