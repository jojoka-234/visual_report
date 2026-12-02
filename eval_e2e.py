"""End-to-end GT eval: full CT-RATE report -> our pipeline -> segment -> spatial Dice vs GT masks.

For each ReXGrounding test case we run the REAL product end to end (split+filter extracts findings
from the raw narrative, the agent segments them) and score predictions against the radiologist masks
by voxel overlap. Writes a server-browsable job dir per case (jobs/e2e_<case>/) so results show up in
Recent Runs after a restart, plus a per-case line to e2e_results.jsonl.

Resumable: a case whose validation.json already exists is skipped. Designed to be re-run after the
5-hour LLM limit resets — it picks up where it left off.

Usage: python eval_e2e.py <ctrate_reports.json> [max_cases]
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
from validate import validate

SRC = Path("/home/j115e/mnt/E132-Projekte/Projects/2024_Max_Moritz_Grounding/"
           "INSTANCE_TEXT_DATASETS/Dataset501_ReXGroundingCT_V2")
JOBS = Path("/home/j115e/rsna_hackathon/backend/jobs")
RESULTS = Path("/home/j115e/rsna_hackathon/backend/e2e_results.jsonl")

REPORTS = json.load(open(sys.argv[1]))
MAX_CASES = int(sys.argv[2]) if len(sys.argv) > 2 else 999


def gt_map_for(case: str) -> dict[str, str]:
    """{instance-label -> gold sentence} from text_prompts_test (keys are stringified label lists)."""
    import ast
    prompts = json.loads((SRC / "text_prompts_test" / f"{case}.json").read_text())
    out: dict[str, str] = {}
    for key, sents in prompts.items():
        for lab in ast.literal_eval(key):
            out[str(int(lab))] = sents[0]
    return out


async def run_case(case: str) -> dict:
    jobdir = JOBS / f"e2e_{case}"
    valp = jobdir / "validation.json"
    if valp.exists():
        return {"case": case, "skipped": True, **json.loads(valp.read_text())["summary"]}

    vol = SRC / "imagesTs" / f"{case}_0000.nii.gz"
    gt = SRC / "labelsTs" / f"{case}.nii.gz"
    rep = REPORTS[case]
    gt_map = gt_map_for(case)

    # Extract findings from the FULL narrative (the real pipeline), then segment.
    findings = await split_report(rep["findings"], rep["impressions"], rep["clinical"])
    await filter_findings(findings)

    jobdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(vol, jobdir / "image.nii.gz")
    shutil.copy(gt, jobdir / "gt.nii.gz")

    results, inst_path = await segment(str(vol), findings, str(jobdir))

    # Pre-generate the bbox overlay so the viewer's first Box toggle is instant (not a ~9 s CT compute).
    if inst_path and Path(inst_path).exists():
        from boxes import write_bbox_volume
        write_bbox_volume(inst_path, str(jobdir / "bbox.nii.gz"))

    val = validate(inst_path or None, str(gt), results, gt_map, mode="spatial")
    valp.write_text(json.dumps(val))

    # server-browsable job snapshot
    job = JobStatus(
        job_id=f"e2e_{case}", status="done", message="",
        label=f"E2E · {case}", created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        gt=gt_map, findings=findings, results=results,
        log=[f"end-to-end eval: {len(results)} regions, {val['summary']}"],
    )
    (jobdir / "job.json").write_text(json.dumps(job.model_dump()))

    s = val["summary"]
    line = {"case": case, "n_gold": s["total_gt"], "n_pred": len(results),
            "detected": s["detected"], "mean_dice_all": s["mean_dice_all"],
            "mean_dice_detected": s["mean_dice_detected"], "extra_preds": s["extra_preds"],
            "n_localizable": sum(f.localizable for f in findings),
            "per_gt": [{"sent": m["gt_sentence"][:70], "dice": 0.0} for m in val["missed"]]
            + [{"sent": pr["gt_sentence"][:70], "dice": pr["dice"]}
               for pr in val["per_result"].values() if pr["gt_label"] is not None]}
    with open(RESULTS, "a") as f:
        f.write(json.dumps(line) + "\n")
    return {"case": case, **s}


async def main():
    cases = sorted(REPORTS)[:MAX_CASES]
    done_ok, done_err = 0, 0
    for i, case in enumerate(cases, 1):
        try:
            r = await run_case(case)
            tag = "skip" if r.get("skipped") else "done"
            print(f"[{i}/{len(cases)}] {tag} {case}: detected={r.get('detected')}/{r.get('total_gt')} "
                  f"meanDice={r.get('mean_dice_all')} extra={r.get('extra_preds')}", flush=True)
            done_ok += 1
        except Exception as e:  # noqa: BLE001
            print(f"[{i}/{len(cases)}] ERROR {case}: {type(e).__name__}: {str(e)[:120]}", flush=True)
            done_err += 1
            # If we hit the usage limit, every later case will fail too — stop early to resume later.
            if "limit" in str(e).lower() or "429" in str(e):
                print("STOP: usage limit reached — resume after reset.", flush=True)
                break
    print(f"\nPROCESSED ok={done_ok} err={done_err} of {len(cases)}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
