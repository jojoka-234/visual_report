"""FastAPI backend for the Visual Report.

Flow (see PLAN.md): receive a CT volume + report text, split the report into findings (LLM), drive
the nnInteractive Agent to segment each, and return per-finding geometry the frontend uses to light
up a sentence's region and jump to it.

Segmentation takes minutes, so it is a job: ``POST /segment`` returns a ``job_id`` immediately and
the work runs in the background; ``GET /jobs/{id}`` polls status, findings and results as they fill
in. Only one segmentation runs at a time (single GPU) via a global lock.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

FRONTEND_DIR = Path(__file__).parent / "frontend"

from schemas import JobStatus

# NB: ``report_split`` (pulls in claude_agent_sdk) and ``segmentation`` (pulls in torch +
# nninteractive_agent) are imported lazily inside ``_run_pipeline`` below, not here. That lets the
# server boot — and serve cached example runs / job files read-only — on a machine without the GPU
# stack installed (the interim CPU demo). On the GPU host the imports just happen the first time a
# real analysis runs.

JOBS_DIR = Path(__file__).parent / "jobs"
JOBS_DIR.mkdir(exist_ok=True)
DEMOS_DIR = Path(__file__).parent / "demos"  # pre-staged cases: <id>/volume.nii.gz + <id>/case.json

app = FastAPI(title="Visual Report backend")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

JOBS: dict[str, JobStatus] = {}
_GPU_LOCK = asyncio.Lock()  # one segmentation at a time (single GPU, one model in VRAM)


def _log(job: JobStatus, line: str) -> None:
    job.log.append(line)


def _persist(job: JobStatus) -> None:
    """Snapshot a job to jobs/<id>/job.json so it survives a server restart and can be reloaded."""
    try:
        data = job.model_dump() if hasattr(job, "model_dump") else job.dict()
        (JOBS_DIR / job.job_id / "job.json").write_text(json.dumps(data))
    except Exception:  # noqa: BLE001 - persistence is best-effort, never fail the request
        pass


def _load_jobs() -> None:
    """Restore previously-finished jobs from disk into memory at startup."""
    for jf in sorted(JOBS_DIR.glob("*/job.json")):
        try:
            data = json.loads(jf.read_text())
            JOBS[data["job_id"]] = JobStatus(**data)
        except Exception:  # noqa: BLE001 - skip a corrupt/partial snapshot
            pass


async def _run_pipeline(job_id: str, image_path: Path, findings_text: str,
                        impressions_text: str, clinical_text: str) -> None:
    job = JOBS[job_id]
    try:
        # Lazy: these drag in claude_agent_sdk / torch, absent on the read-only CPU host.
        from report_split import filter_findings, split_report
        from segmentation import segment

        job.status = "splitting"
        _log(job, "splitting report into findings")
        job.findings = await split_report(findings_text, impressions_text, clinical_text)
        _log(job, f"{len(job.findings)} findings "
                  f"({sum(f.localizable for f in job.findings)} localizable)")

        # Second pass: drop candidates with nothing focal to segment (interpretations,
        # recommendations, fragments). Mutates job.findings in place (sets skip_reason).
        dropped = await filter_findings(job.findings)
        if dropped:
            _log(job, f"filtered out {len(dropped)} non-segmentable: "
                      + "; ".join(f"{f.id} ({f.skip_reason})" for f in dropped))
        _log(job, f"{sum(f.localizable for f in job.findings)} to segment after filter")
        _persist(job)

        job.status = "segmenting"

        def _on_result(r) -> None:
            # Stream each finished region so the viewer can show it before the whole job is done.
            job.results = job.results + [r]

        async with _GPU_LOCK:
            _log(job, "waiting for GPU acquired; starting nnInteractive Agent")
            results, instances_path = await segment(
                str(image_path), job.findings, str(JOBS_DIR / job_id),
                progress_cb=lambda s: _log(job, s),
                result_cb=_on_result,
            )
        # segment() writes instances.nii.gz straight into the job dir (served as-is), so the final
        # list already matches job.results; set it to be safe (identical content).
        job.results = results
        job.status = "done"
        _log(job, f"done: {len(results)} segmented objects")
        _persist(job)
        # Warm the bbox overlay in the background (connected-components is slow for a full CT), so the
        # first Box toggle in the viewer fetches a ready file instead of blocking on generation.
        if instances_path and not (JOBS_DIR / job_id / "bbox.nii.gz").exists():
            from boxes import write_bbox_volume
            asyncio.create_task(
                asyncio.to_thread(write_bbox_volume, str(instances_path), str(JOBS_DIR / job_id / "bbox.nii.gz")))
    except Exception as e:  # noqa: BLE001 - surface any failure to the client
        job.status = "error"
        job.message = f"{type(e).__name__}: {e}"
        _log(job, job.message)
        _persist(job)


def _launch_job(image_bytes: bytes, filename: str, findings: str,
                impressions: str, clinical: str, label: str = "",
                gt_bytes: bytes | None = None, gt_map: dict | None = None,
                demo_id: str = "") -> str:
    """Create a job dir, stage the volume, and start the pipeline. Returns the job id.

    For a GT case, ``gt_bytes`` (the ground-truth instance mask, same geometry as the volume) and
    ``gt_map`` ({label-value -> sentence}) are stored so the run can be scored against ground truth.
    """
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    (job_dir / "input").mkdir(parents=True, exist_ok=True)
    name = filename or "image.nii.gz"
    image_path = job_dir / "input" / name
    image_path.write_bytes(image_bytes)
    # Expose the base volume to the viewer under a stable name (CT-RATE / demos are nii.gz).
    (job_dir / "image.nii.gz").write_bytes(image_bytes)
    if gt_bytes is not None:
        (job_dir / "gt.nii.gz").write_bytes(gt_bytes)
    job = JobStatus(job_id=job_id, status="queued", message="",
                    label=label or name, created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    gt=gt_map or {}, demo=demo_id)
    JOBS[job_id] = job
    _persist(job)
    asyncio.create_task(_run_pipeline(job_id, image_path, findings, impressions, clinical))
    return job_id


@app.post("/segment")
async def start_segment(
    image: UploadFile,
    findings: str = Form(...),
    impressions: str = Form(""),
    clinical: str = Form(""),
) -> dict:
    job_id = _launch_job(await image.read(), image.filename or "image.nii.gz",
                         findings, impressions, clinical)
    return {"job_id": job_id}


def _existing_run_for(demo_id: str) -> str | None:
    """The job id of a finished run already computed for this example, or None.

    Lets a click on an example reload an existing result instantly instead of re-running the
    pipeline (which needs the LLM + GPU). Picks the newest finished run. A done run with zero
    segmented regions still counts — for a "bad" case that found nothing, that empty result (with
    the GT shown in green) IS the thing to demonstrate, so we reload it rather than recompute.
    """
    hits = [j for j in JOBS.values() if j.demo == demo_id and j.status == "done"]
    if not hits:
        return None
    hits.sort(key=lambda j: j.created, reverse=True)  # newest first
    return hits[0].job_id


@app.get("/demos")
async def list_demos() -> list[dict]:
    """Pre-staged example cases (volume already on the server) for one-click demoing."""
    out: list[dict] = []
    if DEMOS_DIR.exists():
        for d in sorted(DEMOS_DIR.iterdir()):
            case = d / "case.json"
            if (d / "volume.nii.gz").exists() and case.exists():
                c = json.loads(case.read_text())
                out.append({
                    "id": d.name, "title": c.get("title", d.name),
                    "clinical": c.get("clinical", ""), "findings": c.get("findings", ""),
                    "impressions": c.get("impressions", ""),
                    "is_gt": bool(c.get("is_gt", False)),
                    "quality": c.get("quality", ""),  # "good" | "bad" for the curated showcase cases, else ""
                    "has_run": _existing_run_for(d.name) is not None,  # already computed → instant reload
                })
    # Ground-truth cases first (the user starts validation there), then the rest, each alphabetical.
    out.sort(key=lambda c: (not c["is_gt"], c["title"]))
    return out


@app.post("/demos/{demo_id}")
async def start_demo(demo_id: str) -> dict:
    d = DEMOS_DIR / demo_id
    vol = d / "volume.nii.gz"
    case = d / "case.json"
    if not vol.exists() or not case.exists():
        raise HTTPException(404, "unknown demo case")
    c = json.loads(case.read_text())
    # If this example already has a finished run, reload it instead of recomputing (instant, no LLM).
    existing = _existing_run_for(demo_id)
    if existing is not None:
        return {"job_id": existing, "case": c, "reused": True}
    gt_file = d / "gt.nii.gz"
    gt_bytes = gt_file.read_bytes() if (c.get("is_gt") and gt_file.exists()) else None
    job_id = _launch_job(vol.read_bytes(), f"{demo_id}.nii.gz",
                         c.get("findings", ""), c.get("impressions", ""), c.get("clinical", ""),
                         label=c.get("title", demo_id),
                         gt_bytes=gt_bytes, gt_map=c.get("gt") if gt_bytes else None,
                         demo_id=demo_id)
    return {"job_id": job_id, "case": c, "reused": False}


@app.get("/runs")
async def list_runs() -> list[dict]:
    """Finished runs that can be reloaded without re-analysing (newest first)."""
    out: list[dict] = []
    for job in JOBS.values():
        if job.status != "done" or not (JOBS_DIR / job.job_id / "instances.nii.gz").exists():
            continue
        out.append({
            "job_id": job.job_id, "label": job.label or job.job_id, "created": job.created,
            "n_results": len(job.results), "n_findings": len(job.findings),
        })
    out.sort(key=lambda r: r["created"], reverse=True)
    return out


@app.get("/jobs/{job_id}")
async def get_job(job_id: str) -> JobStatus:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job")
    return job


# Job files never change once written, so let the browser cache them hard — revisiting an old run
# (clicking it again in Recent runs) then serves the big CT from cache instead of re-downloading it.
_IMMUTABLE = {"Cache-Control": "public, max-age=31536000, immutable"}

@app.get("/jobs/{job_id}/instances.nii.gz")
async def get_instances(job_id: str) -> FileResponse:
    p = JOBS_DIR / job_id / "instances.nii.gz"
    if not p.exists():
        raise HTTPException(404, "instances not ready")
    return FileResponse(p, media_type="application/gzip", filename="instances.nii.gz", headers=_IMMUTABLE)


@app.get("/jobs/{job_id}/image.nii.gz")
async def get_image(job_id: str) -> FileResponse:
    # Full resolution: the overlay mask, the bbox shells and the jump seeds all live on this grid, so
    # everything aligns. (An in-plane 2x "display" copy was tried for faster loads, but it halved small
    # lesions into near-invisible specks and fattened the boxes, so it was reverted.)
    p = JOBS_DIR / job_id / "image.nii.gz"
    if not p.exists():
        raise HTTPException(404, "image not found")
    return FileResponse(p, media_type="application/gzip", filename="image.nii.gz", headers=_IMMUTABLE)


# Offload the big base-volume transfer off this box when configured, so a small instance is not the
# bottleneck for remote viewers. Two optional mechanisms (both point at a `.nii` object that carries
# `Content-Encoding: gzip` metadata, so native decode still applies):
#   IMAGE_CDN_BASE   static base (e.g. a CloudFront domain) -> 302 to {base}/jobs/{id}/image.nii
#   IMAGE_S3_BUCKET  presign a GET on a private S3 object  -> 302 to the signed URL
# Either way we fall back to streaming the local file if the redirect can't be built.
IMAGE_CDN_BASE = os.environ.get("IMAGE_CDN_BASE", "").rstrip("/")
IMAGE_S3_BUCKET = os.environ.get("IMAGE_S3_BUCKET", "")
IMAGE_S3_PREFIX = os.environ.get("IMAGE_S3_PREFIX", "app/jobs").strip("/")
IMAGE_S3_REGION = os.environ.get("IMAGE_S3_REGION") or os.environ.get("AWS_REGION") or "eu-north-1"

_s3_client = None


def _s3():
    global _s3_client
    if _s3_client is None:
        import boto3
        from botocore.config import Config
        _s3_client = boto3.client("s3", region_name=IMAGE_S3_REGION,
                                  config=Config(signature_version="s3v4"))
    return _s3_client


@app.get("/jobs/{job_id}/image.nii")
async def get_image_nii(job_id: str):
    # Same full-res gzip bytes as image.nii.gz, but served as a .nii with `Content-Encoding: gzip`, so
    # the BROWSER gunzips natively (fast, off-thread) and NiiVue skips its slow main-thread JS gunzip.
    # Transfer size is byte-for-byte identical; this only moves decompression off JavaScript.
    p = JOBS_DIR / job_id / "image.nii.gz"
    if not p.exists():
        raise HTTPException(404, "image not found")
    if IMAGE_CDN_BASE:
        return RedirectResponse(f"{IMAGE_CDN_BASE}/jobs/{job_id}/image.nii", status_code=302)
    if IMAGE_S3_BUCKET:
        try:
            key = f"{IMAGE_S3_PREFIX}/{job_id}/image.nii"
            url = await asyncio.to_thread(
                _s3().generate_presigned_url, "get_object",
                Params={"Bucket": IMAGE_S3_BUCKET, "Key": key}, ExpiresIn=3600)
            # Cache the redirect briefly: NiiVue fetches a volume in two steps (a probe then the data),
            # and without this each step re-hits here and gets a NEW presigned URL, re-downloading the
            # whole volume. A short-lived cached 302 makes both steps resolve to the same URL, whose S3
            # response is immutable, so the volume is pulled from S3 once. 300 s << the 3600 s signature.
            return RedirectResponse(url, status_code=302,
                                    headers={"Cache-Control": "private, max-age=300"})
        except Exception:
            logging.getLogger("uvicorn.error").warning("S3 presign failed for %s, serving local", job_id)
    return FileResponse(p, media_type="application/octet-stream", filename="image.nii",
                        headers={**_IMMUTABLE, "Content-Encoding": "gzip"})


@app.get("/jobs/{job_id}/lesions")
async def get_lesions(job_id: str) -> dict:
    """Per-finding connected components (for multi-lesion click-cycling) AND the per-component in-mask
    seed the viewer jumps to. Computed from the full-res instance map and cached. Keys are the label
    ids (as strings in JSON)."""
    inst = JOBS_DIR / job_id / "instances.nii.gz"
    if not inst.exists():
        raise HTTPException(404, "instances not ready")
    cache = JOBS_DIR / job_id / "lesions.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from boxes import compute_lesions
    comps = await asyncio.to_thread(compute_lesions, str(inst))
    data = {str(k): v for k, v in comps.items()}
    cache.write_text(json.dumps(data))
    return data


@app.get("/jobs/{job_id}/bbox.nii.gz")
async def get_bbox(job_id: str) -> FileResponse:
    """A hollow bounding-box overlay (6 thin faces per lesion) so the viewer can show boxes instead of
    filled masks. Built from the full-res instance map and cached."""
    inst = JOBS_DIR / job_id / "instances.nii.gz"
    if not inst.exists():
        raise HTTPException(404, "instances not ready")
    bb = JOBS_DIR / job_id / "bbox.nii.gz"
    if not bb.exists():
        from boxes import write_bbox_volume
        await asyncio.to_thread(write_bbox_volume, str(inst), str(bb))
    return FileResponse(bb, media_type="application/gzip", filename="bbox.nii.gz", headers=_IMMUTABLE)


@app.get("/jobs/{job_id}/gt.nii.gz")
async def get_gt(job_id: str) -> FileResponse:
    """Ground-truth instance mask (GT cases only), for the GT overlay view."""
    p = JOBS_DIR / job_id / "gt.nii.gz"
    if not p.exists():
        raise HTTPException(404, "no ground truth for this job")
    return FileResponse(p, media_type="application/gzip", filename="gt.nii.gz", headers=_IMMUTABLE)


@app.get("/jobs/{job_id}/validation")
async def get_validation(job_id: str) -> dict:
    """Per-finding Dice/IoU of predictions vs ground truth (GT cases only). Computed once, cached."""
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job")
    if not job.gt:
        raise HTTPException(404, "not a ground-truth case")
    gt = JOBS_DIR / job_id / "gt.nii.gz"
    if not gt.exists():
        raise HTTPException(404, "no ground truth for this job")
    # The run must have finished; instances may be absent if the agent localized nothing (all missed).
    if job.status not in ("done", "error"):
        raise HTTPException(409, "run not finished")
    inst = JOBS_DIR / job_id / "instances.nii.gz"
    cache = JOBS_DIR / job_id / "validation.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from validate import validate
    inst_arg = str(inst) if inst.exists() else None
    data = await asyncio.to_thread(validate, inst_arg, str(gt), job.results, job.gt)
    cache.write_text(json.dumps(data))
    return data


@app.get("/health")
async def health() -> dict:
    return {"ok": True, "jobs": len(JOBS)}


@app.get("/config")
async def config() -> dict:
    """Frontend runtime config. On the public read-only deployment the gate sets DEMO_BANNER=1 (and
    DEMO_GITHUB_URL) so the UI shows a 'cached demo, no live GPU' banner; unset on the full GPU host
    and the workstation, so the banner stays hidden there."""
    import os
    return {
        "demo": os.environ.get("DEMO_BANNER", "") == "1",
        "github": os.environ.get("DEMO_GITHUB_URL", ""),
    }


# Restore finished jobs from previous sessions so they appear in the Recent-runs list.
_load_jobs()

# Serve the frontend (index.html, app.js, vendored NiiVue) at / — same origin as the API, so the
# whole thing is reachable over the VPN on one port. Mounted last so it never shadows API routes.
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")


if __name__ == "__main__":
    import os

    import uvicorn

    # Bind to 0.0.0.0 so a MacBook on the VPN can reach http://e230-pc015.inet.dkfz-heidelberg.de:8000/
    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8000")))
