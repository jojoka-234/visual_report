"""Aggregate the end-to-end sweep (e2e_results.jsonl) into the morning report.

Reports: detection rate (recall), Dice (overall + detected), out-of-scope extras, and the key
focal-vs-diffuse breakdown that explains where grounding is trustworthy.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("e2e_results.jsonl")

DIFFUSE = re.compile(r"\b(both|bilateral|diffuse|diffusely|multiple|several|scattered|widespread|"
                     r"throughout|all segments|all lobes|multifocal|emphysema|mosaic)\b", re.I)


def is_diffuse(sent: str) -> bool:
    return bool(DIFFUSE.search(sent))


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def main():
    lines = [json.loads(x) for x in RESULTS.read_text().splitlines() if x.strip()]
    if not lines:
        print("no results yet")
        return
    cases = len(lines)
    tot_gold = sum(r["n_gold"] for r in lines)
    tot_det = sum(r["detected"] for r in lines)
    tot_pred = sum(r["n_pred"] for r in lines)
    tot_extra = sum(r.get("extra_preds", 0) for r in lines)

    # per-GT-finding Dice, split focal vs diffuse
    focal, diffuse = [], []
    for r in lines:
        for g in r.get("per_gt", []):
            (diffuse if is_diffuse(g["sent"]) else focal).append(g["dice"])
    all_dice = focal + diffuse
    det_dice = [d for d in all_dice if d > 0]

    print(f"=== END-TO-END GT SWEEP ({cases} cases) ===")
    print(f"GT findings: {tot_gold} | detected (any overlap): {tot_det} "
          f"= RECALL {tot_det/tot_gold:.3f}")
    print(f"Predictions: {tot_pred} ({tot_extra} out-of-scope extras, "
          f"~{tot_extra/cases:.1f}/case — heart/mediastinum etc., not errors vs lung GT)")
    print(f"Mean Dice over ALL GT findings (missed=0): {mean(all_dice):.3f}")
    print(f"Mean Dice over DETECTED GT findings:       {mean(det_dice):.3f}")
    print()
    print("--- FOCAL vs DIFFUSE GT findings ---")
    for name, xs in (("focal ", focal), ("diffuse", diffuse)):
        det = [d for d in xs if d > 0]
        print(f"  {name}: n={len(xs):3d} | detected={len(det):3d} ({len(det)/len(xs)*100 if xs else 0:.0f}%) "
              f"| meanDice(all)={mean(xs):.3f} | meanDice(detected)={mean(det):.3f}")
    print()
    # Dice histogram
    buckets = {"0.0": 0, "0-.1": 0, ".1-.3": 0, ".3-.5": 0, ".5-.7": 0, ".7+": 0}
    for d in all_dice:
        k = ("0.0" if d == 0 else "0-.1" if d < .1 else ".1-.3" if d < .3 else
             ".3-.5" if d < .5 else ".5-.7" if d < .7 else ".7+")
        buckets[k] += 1
    print("--- Dice distribution (all GT findings) ---")
    for k, v in buckets.items():
        print(f"  {k:5}: {'#'*v} {v}")
    print()
    # best + worst cases
    ranked = sorted(lines, key=lambda r: r["mean_dice_all"], reverse=True)
    print("--- best cases ---")
    for r in ranked[:5]:
        print(f"  {r['case']}: Dice {r['mean_dice_all']:.2f} det {r['detected']}/{r['n_gold']}")
    print("--- worst cases ---")
    for r in ranked[-5:]:
        print(f"  {r['case']}: Dice {r['mean_dice_all']:.2f} det {r['detected']}/{r['n_gold']}")


if __name__ == "__main__":
    main()
