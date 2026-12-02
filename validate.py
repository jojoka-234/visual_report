"""Ground-truth validation: Dice/IoU of each predicted region against the GT instance mask.

GT cases feed the ground-truth sentences in as the report, so a predicted finding maps to a GT
label by *sentence identity* (clean per-finding score). We also compute the best *spatial* overlap
as a fallback/cross-check (did the region land on any GT finding at all?). GT labels that no
prediction matched are reported as "missed" so recall is visible, not hidden.
"""
from __future__ import annotations

import difflib
import os
import re

import nibabel as nib
import numpy as np


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def _dice_iou(pred_sz: int, gt_sz: int, inter: int) -> tuple[float, float]:
    denom = pred_sz + gt_sz
    union = denom - inter
    return (2 * inter / denom if denom else 0.0, inter / union if union else 0.0)


def _validate_spatial(inst, gt, gt_labels: dict[int, str], gt_size: dict[int, int],
                      results: list) -> dict:
    """End-to-end scoring: match each prediction to the GT label it overlaps most (by Dice).

    GT-centric recall: each GT finding scores the BEST Dice any prediction achieved on it. Predictions
    overlapping no GT label are reported as ``extra_preds`` (out-of-scope, e.g. heart/mediastinum — not
    errors against a lung/pleural-only GT). Output shape matches the sentence mode (per_result/missed/
    summary) so the frontend renders badges unchanged.
    """
    per_result: dict[str, dict] = {}
    gt_best = {lab: {"dice": 0.0, "pred": None} for lab in gt_labels}
    extra_preds: list[dict] = []

    for r in (results if inst is not None else []):
        pred = inst == r.label_value
        psz = int(pred.sum())
        best_lab, best_dice, best_iou = None, 0.0, 0.0
        if psz:
            labs, counts = np.unique(gt[pred], return_counts=True)
            for lab, inter in zip(labs.tolist(), counts.tolist()):
                if lab == 0 or lab not in gt_labels:
                    continue
                dice, iou = _dice_iou(psz, gt_size[lab], int(inter))
                if dice > best_dice:
                    best_dice, best_iou, best_lab = dice, iou, lab
        if best_lab is not None:
            per_result[r.id] = {
                "gt_label": best_lab, "gt_sentence": gt_labels[best_lab], "gt_voxels": gt_size[best_lab],
                "pred_voxels": psz, "dice": round(best_dice, 3), "iou": round(best_iou, 3),
                "matched_by": "overlap", "match_ratio": 0.0,
            }
            if best_dice > gt_best[best_lab]["dice"]:
                gt_best[best_lab] = {"dice": best_dice, "pred": r.id}
        else:
            per_result[r.id] = {
                "gt_label": None, "gt_sentence": "", "gt_voxels": 0, "pred_voxels": psz,
                "dice": 0.0, "iou": 0.0, "matched_by": "none", "match_ratio": 0.0,
            }
            extra_preds.append({"pred": r.id, "target": getattr(r, "target", ""), "pred_voxels": psz})

    missed = [{"gt_label": lab, "gt_sentence": gt_labels[lab], "gt_voxels": gt_size[lab]}
              for lab in gt_labels if gt_best[lab]["dice"] == 0]
    gt_dices = [gt_best[lab]["dice"] for lab in gt_labels]
    total_gt = len(gt_labels)
    detected = sum(1 for d in gt_dices if d > 0)
    det = [d for d in gt_dices if d > 0]
    summary = {
        "mean_dice_all": round(sum(gt_dices) / total_gt, 3) if total_gt else 0.0,
        "mean_dice_detected": round(sum(det) / len(det), 3) if det else 0.0,
        "detected": detected, "total_gt": total_gt, "extra_preds": len(extra_preds), "mode": "spatial",
    }
    return {"per_result": per_result, "missed": missed, "summary": summary, "extra_preds": extra_preds}


def validate(instances_path: str | None, gt_path: str, results: list, gt_map: dict[str, str],
             mode: str = "sentence") -> dict:
    """results: list of SegResult (needs .id, .sentence, .label_value). gt_map: {label_str -> sentence}.

    ``instances_path`` may be missing (the agent localized nothing): then every GT finding is 'missed'.
    ``mode``:
      - "sentence": prediction<->GT matched by sentence identity (for distilled-sentence input);
      - "spatial": matched by voxel overlap (for end-to-end, where our sentences != gold sentences).
    """
    gt = np.asanyarray(nib.load(gt_path).dataobj)
    gt_labels = {int(k): v for k, v in gt_map.items()}
    gt_size = {lab: int((gt == lab).sum()) for lab in gt_labels}

    inst = None
    if instances_path and os.path.exists(instances_path):
        inst = np.asanyarray(nib.load(instances_path).dataobj)

    if mode == "spatial":
        return _validate_spatial(inst, gt, gt_labels, gt_size, results)

    per_result: dict[str, dict] = {}
    matched_gt: set[int] = set()

    for r in (results if inst is not None else []):
        pred = inst == r.label_value
        psz = int(pred.sum())

        # Primary: match this prediction's sentence to a GT sentence (we fed GT sentences verbatim).
        best_lab, best_ratio = None, 0.0
        for lab, sent in gt_labels.items():
            ratio = difflib.SequenceMatcher(None, _norm(r.sentence), _norm(sent)).ratio()
            if ratio > best_ratio:
                best_ratio, best_lab = ratio, lab

        # Cross-check: which GT label does the region actually overlap most?
        sp_lab, sp_inter = None, 0
        if psz:
            labs, counts = np.unique(gt[pred], return_counts=True)
            for lab, c in zip(labs.tolist(), counts.tolist()):
                if lab != 0 and c > sp_inter:
                    sp_inter, sp_lab = c, lab

        matched_by = "sentence" if best_ratio >= 0.5 else ("overlap" if sp_lab else "none")
        gl = best_lab if best_ratio >= 0.5 else sp_lab

        if gl is not None:
            matched_gt.add(gl)
            gsz = gt_size.get(gl, int((gt == gl).sum()))
            inter = int((pred & (gt == gl)).sum())
            dice, iou = _dice_iou(psz, gsz, inter)
            per_result[r.id] = {
                "gt_label": gl, "gt_sentence": gt_labels.get(gl, ""), "gt_voxels": gsz,
                "pred_voxels": psz, "dice": round(dice, 3), "iou": round(iou, 3),
                "matched_by": matched_by, "match_ratio": round(best_ratio, 2),
            }
        else:
            per_result[r.id] = {
                "gt_label": None, "gt_sentence": "", "gt_voxels": 0, "pred_voxels": psz,
                "dice": 0.0, "iou": 0.0, "matched_by": "none", "match_ratio": round(best_ratio, 2),
            }

    missed = [
        {"gt_label": lab, "gt_sentence": gt_labels[lab], "gt_voxels": gt_size[lab]}
        for lab in gt_labels if lab not in matched_gt
    ]

    dices = [v["dice"] for v in per_result.values() if v["gt_label"] is not None]
    total_gt = len(gt_labels)
    detected = len(matched_gt)
    # recall-weighted mean: missed GT findings count as Dice 0
    mean_all = (sum(dices) + 0.0 * len(missed)) / total_gt if total_gt else 0.0
    mean_det = sum(dices) / len(dices) if dices else 0.0
    summary = {
        "mean_dice_all": round(mean_all, 3), "mean_dice_detected": round(mean_det, 3),
        "detected": detected, "total_gt": total_gt,
    }
    return {"per_result": per_result, "missed": missed, "summary": summary}
