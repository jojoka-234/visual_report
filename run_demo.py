"""Pre-run no-GT demo cases through the real pipeline and save browsable job dirs.

For each demos/<name>/ (volume.nii.gz + case.json) we run the product end to end
(split+filter extracts findings from the narrative, the agent segments them) and write
jobs/demo_<name>/ so the result shows up in Recent Runs after a server restart. No GT,
no scoring — these datasets have no local lesion masks; they demo cross-modality reach.

Resumable: a case whose jobs/demo_<name>/instances.nii.gz already exists is skipped.

Usage: python run_demo.py <demo_name> [<demo_name> ...]
"""
from __future__ import annotations

import asyncio
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from report_split import filter_findings, split_report
from schemas import JobStatus
from segmentation import segment

ROOT = Path("/home/j115e/rsna_hackathon/backend")
DEMOS = ROOT / "demos"
JOBS = ROOT / "jobs"


async def run_case(name: str) -> dict:
    d = DEMOS / name
    vol = d / "volume.nii.gz"
    case = json.loads((d / "case.json").read_text())
    jobdir = JOBS / f"demo_{name}"
    if (jobdir / "instances.nii.gz").exists():
        return {"case": name, "skipped": True, "n": len(json.loads((jobdir / "job.json").read_text())["results"])}

    findings = await split_report(case.get("findings", ""), case.get("impressions", ""), case.get("clinical", ""))
    await filter_findings(findings)

    jobdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(vol, jobdir / "image.nii.gz")

    results, _ = await segment(str(vol), findings, str(jobdir))

    # Pre-generate the bbox overlay so the viewer's first Box toggle is instant (not a ~9 s CT compute).
    inst = jobdir / "instances.nii.gz"
    if inst.exists():
        from boxes import write_bbox_volume
        write_bbox_volume(str(inst), str(jobdir / "bbox.nii.gz"))

    job = JobStatus(
        job_id=f"demo_{name}", status="done", message="",
        label=case.get("title", name),
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        findings=findings, results=results,
        log=[f"demo run: {len(results)} regions from {sum(f.localizable for f in findings)} localizable findings"],
    )
    (jobdir / "job.json").write_text(json.dumps(job.model_dump()))
    return {"case": name, "n_localizable": sum(f.localizable for f in findings), "n_seg": len(results)}


async def main():
    names = sys.argv[1:]
    for i, name in enumerate(names, 1):
        try:
            r = await run_case(name)
            tag = "skip" if r.get("skipped") else "done"
            print(f"[{i}/{len(names)}] {tag} {name}: "
                  f"localizable={r.get('n_localizable')} segmented={r.get('n_seg', r.get('n'))}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{i}/{len(names)}] ERROR {name}: {type(e).__name__}: {str(e)[:150]}", flush=True)
            if "limit" in str(e).lower() or "429" in str(e):
                print("STOP: usage limit reached — resume after reset.", flush=True)
                break
    print("DONE", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
