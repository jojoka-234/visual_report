"""Text-only eval of our split+filter against ReXGrounding's extracted findings (gold).

For each of the 50 ReXGrounding test cases: run our pipeline (split_report -> filter_findings) on the
FULL CT-RATE report, then an LLM judge aligns our localizable findings to the gold findings. We report
RECALL (gold findings our pipeline caught) — the metric that matters, since gold is lung/pleural only,
so our 'extra' findings (heart, mediastinum, thyroid...) are out of scope, not errors. No GPU.

Usage: python eval_filter.py <gold.json> <ctrate_reports.json> <out.json>
"""
from __future__ import annotations

import asyncio
import json
import sys

from claude_agent_sdk import AssistantMessage, ClaudeAgentOptions, TextBlock, query
from report_split import _extract_json_array, filter_findings, split_report

GOLD = json.load(open(sys.argv[1]))
REPORTS = json.load(open(sys.argv[2]))
OUT = sys.argv[3]

JUDGE_SYS = """You compare two lists of findings from the SAME chest-CT report.
GOLD = reference findings (radiologist-grade; lung and pleural abnormalities only).
OURS = findings an automated system extracted from the free-text report.

For each GOLD finding, decide whether OURS contains a finding describing the SAME abnormality: same
finding TYPE and same anatomical LOCATION. Wording and granularity may differ — a broad "nodules in
both lungs" in OURS matches a "nodule in the right lower lobe" GOLD if it is clearly the same finding.
A different finding type (atelectasis vs nodule) or a clearly different location is NOT a match.

Return ONLY a JSON array, one element per GOLD finding in input order, no prose:
{"gold": <index int>, "match": <bool>, "our": "<matching our id, or ''>"}"""


async def judge(gold: list[str], ours: list) -> list[dict]:
    g = "\n".join(f"{i}: {s}" for i, s in enumerate(gold))
    o = "\n".join(f'{f.id}: "{f.sentence}" (target: {f.target})' for f in ours) or "(none)"
    prompt = f"GOLD findings:\n{g}\n\nOURS:\n{o}\n\nReturn the JSON array now."
    opts = ClaudeAgentOptions(model="sonnet", system_prompt=JUDGE_SYS, allowed_tools=[],
                              setting_sources=[], permission_mode="dontAsk")
    chunks: list[str] = []
    async for msg in query(prompt=prompt, options=opts):
        if isinstance(msg, AssistantMessage):
            for b in msg.content:
                if isinstance(b, TextBlock):
                    chunks.append(b.text)
    return _extract_json_array("".join(chunks))


async def eval_case(case: str) -> dict:
    rep = REPORTS[case]
    findings = await split_report(rep["findings"], rep["impressions"], rep["clinical"])
    await filter_findings(findings)
    ours = [f for f in findings if f.localizable]
    gold = GOLD[case]["gold_findings"]
    verdicts = await judge(gold, ours)
    matched_ids = {str(v.get("our", "")) for v in verdicts if v.get("match")}
    return {
        "case": case, "n_gold": len(gold), "n_ours": len(ours),
        "matched": sum(1 for v in verdicts if v.get("match")),
        "gold": gold, "ours": [f.sentence for f in ours],
        "our_targets": [f.target for f in ours],
        "extras": [f.sentence for f in ours if f.id not in matched_ids],
        "verdicts": verdicts,
    }


async def main():
    sem = asyncio.Semaphore(4)

    async def run(c):
        async with sem:
            try:
                return await eval_case(c)
            except Exception as e:  # noqa: BLE001
                return {"case": c, "error": f"{type(e).__name__}: {e}"[:140]}

    res = await asyncio.gather(*[run(c) for c in GOLD])
    json.dump(res, open(OUT, "w"), indent=1)

    ok = [r for r in res if "error" not in r]
    errs = [r for r in res if "error" in r]
    tg = sum(r["n_gold"] for r in ok)
    tm = sum(r["matched"] for r in ok)
    to = sum(r["n_ours"] for r in ok)
    print(f"cases={len(res)} ok={len(ok)} errors={len(errs)}")
    if errs:
        print("  first error:", errs[0])
    print(f"GOLD findings={tg}  matched={tm}  RECALL={tm/tg:.3f}" if tg else "no gold")
    print(f"OUR localizable findings={to}  (extras beyond matched = {to - tm})")
    bad = sorted((r for r in ok if r["n_gold"]), key=lambda r: r["matched"] / r["n_gold"])
    print("worst-recall cases:")
    for r in bad[:10]:
        print(f"  {r['case']}: {r['matched']}/{r['n_gold']} gold caught | ours={r['n_ours']}")


if __name__ == "__main__":
    asyncio.run(main())
