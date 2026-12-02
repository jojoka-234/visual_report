"""Split a radiology report into individual, localizable findings via an LLM.

Uses ``claude_agent_sdk.query`` for a single tool-less LLM call, so it authenticates through the
same Claude Code login the segmentation agent uses (no API key needed). The model is asked for a
strict JSON array; we parse it defensively.

Each finding becomes one segmentation target for nnInteractive. Pure negations ("no pericardial
effusion"), technique lines and non-anatomical statements are marked ``localizable=False`` so the
pipeline does not try to segment them (but the frontend can still show them).
"""

from __future__ import annotations

import json
import re

from schemas import Finding

SPLIT_MODEL = "sonnet"  # fast + good enough for sentence extraction; bump to "opus" if needed
FILTER_MODEL = "sonnet"  # second pass: judge which candidates are actually segmentable

_SYSTEM = """You are a radiology report parser. You turn a radiology report (CT, MRI or any other \
modality, any body region) into a JSON list of findings, one per distinct observation, so each can \
be located in the scan.

Rules:
- Split FINDINGS and IMPRESSIONS into individual observations (one per statement). Keep EVERY \
statement in the list (the whole report is shown to the reader), and set `localizable` per below.
- `localizable` = true ONLY for a POSITIVE / ABNORMAL finding — something a radiologist would point \
to in the image: a mass, nodule, lesion, cyst, stone/cholelithiasis, hernia, effusion, an enlarged / \
heterogeneous / thickened organ, calcification, consolidation, opacity, a post-treatment change, etc. \
INCLUDE incidental findings (e.g. gallstones, renal cyst, adrenal nodule, bone lesion, thyroid nodule).
- `localizable` = false for: normal-structure descriptions ("trachea in the midline", "heart size is \
normal", "bronchi are open", "mediastinal structures are natural"), pure negations ("no pleural \
effusion", "no space-occupying lesion"), technique/quality notes ("non-contrast examination", \
"limited by motion") and recommendations ("US control is recommended").
- For a localizable finding, give a concise `target` naming the structure a radiologist would point \
to and outline, in whatever modality or body region the report covers (e.g. "right upper lobe lung \
nodule", "liver lesion", "left kidney", "thyroid", "hiatal hernia", "meningioma", "cerebellar \
metastasis", "prostate lesion"). Prefer the organ/structure; keep laterality / lobe / segment if stated.
- `source` = "findings" or "impressions". Keep `sentence` verbatim.

Return ONLY a JSON array, no prose. Each element:
{"sentence": str, "target": str, "localizable": bool, "source": "findings"|"impressions"}"""

_FILTER_SYSTEM = """You are a radiology segmentation gatekeeper. You are given candidate findings \
that an earlier step marked as "localizable". Your ONE job: decide, for each, whether it describes \
an OBSERVABLE, DELINEABLE abnormality that could actually be outlined in the image (any modality).

segmentable = true when the sentence names a concrete thing to point at in the image:
- a focal lesion: mass, nodule, lesion, cyst, stone/calculus, calcification, consolidation, focal \
opacity, effusion, hernia, aneurysm;
- an organ whose described abnormality is visible: enlarged / heterogeneous / thickened / \
atrophied organ, wall thickening, a focal density change with a definite location.

segmentable = false when there is nothing focal to outline, even if an anatomical word appears:
- an interpretation / diagnostic conclusion ("evaluated in favor of secondary changes", \
"consistent with...", "in favor of...", "post-treatment changes" with no focal structure);
- a recommendation ("US control is recommended"), a comparison / stability note ("stable", \
"unchanged", "regressed"), a question with no finding;
- a section header or sentence fragment ("on the following series;", "when examined;");
- a normal-structure description or a negation that slipped through.

Be conservative: when a sentence clearly points to a real structure, keep it (true). Only drop \
sentences that genuinely have nothing to segment.

DEDUPLICATION: reports often restate the same finding in both Findings and Impressions (e.g. \
"Sliding type hiatal hernia was observed." and later "Hiatal hernia."). For a candidate that refers \
to the SAME physical finding as an EARLIER candidate in the list — same structure AND same location \
AND same extent — set `duplicate_of` to that earlier candidate's id. Two genuinely distinct lesions \
(different location or different organ) are NOT duplicates, even if worded similarly. Use "" when it \
is not a duplicate.
Differences in LATERALITY or EXTENT make findings DISTINCT, not duplicates: "nodules in BOTH lungs" \
is NOT a duplicate of "nodule in the LEFT UPPER LOBE" (wider extent); "bilateral effusion" is NOT a \
duplicate of "right effusion"; "diffuse" is NOT a duplicate of a single focal site. NEVER mark a \
BROADER finding as a duplicate of a NARROWER one — if anything the narrower one is the subset. When \
unsure whether two findings cover the same extent, keep them separate (do not dedupe).

Return ONLY a JSON array, one element per input id, in the same order, no prose:
{"id": str, "segmentable": bool, "reason": str, "duplicate_of": str}
`reason` is a SHORT phrase (<= 8 words) explaining why it is NOT segmentable; use "" when \
segmentable is true. `duplicate_of` is an earlier id or ""."""


_USER_TMPL = """ClinicalInformation: {clinical}

Findings: {findings}

Impressions: {impressions}

Return the JSON array now."""


# Words that signal a WIDER anatomical extent. A finding carrying one that its proposed duplicate
# does not is BROADER — collapsing it would shrink coverage, so we refuse that merge in code.
_SCOPE_WORDS = ("both", "bilateral", "diffuse", "multiple", "several", "scattered", "widespread",
                "throughout", "all segments", "all lobes", "multifocal", "diffusely")


def _is_broader(a: str, b: str) -> bool:
    """True if sentence ``a`` names a wider extent than ``b`` (has a scope word ``b`` lacks)."""
    al, bl = a.lower(), b.lower()
    return any(w in al and w not in bl for w in _SCOPE_WORDS)


def _extract_json_array(text: str):
    """Pull the first top-level JSON array out of the model's reply."""
    # Strip code fences if present.
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    start = text.find("[")
    if start == -1:
        raise ValueError(f"no JSON array in model reply: {text[:200]!r}")
    # Find the matching closing bracket.
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "[":
            depth += 1
        elif text[i] == "]":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError("unterminated JSON array in model reply")


async def split_report(findings_text: str, impressions_text: str = "", clinical_text: str = "") -> list[Finding]:
    """Return the list of findings parsed from the report (localizable and not)."""
    from claude_agent_sdk import AssistantMessage, ClaudeAgentOptions, TextBlock, query

    prompt = _USER_TMPL.format(
        clinical=clinical_text.strip() or "Not given.",
        findings=findings_text.strip() or "(none)",
        impressions=impressions_text.strip() or "(none)",
    )
    options = ClaudeAgentOptions(
        model=SPLIT_MODEL,
        system_prompt=_SYSTEM,
        allowed_tools=[],
        setting_sources=[],  # do not load the user's CLAUDE.md / settings
        permission_mode="dontAsk",
    )

    chunks: list[str] = []
    async for msg in query(prompt=prompt, options=options):
        if isinstance(msg, AssistantMessage):
            for block in msg.content:
                if isinstance(block, TextBlock):
                    chunks.append(block.text)
    raw = _extract_json_array("".join(chunks))

    out: list[Finding] = []
    for i, item in enumerate(raw, start=1):
        out.append(
            Finding(
                id=f"f{i}",
                sentence=str(item.get("sentence", "")).strip(),
                target=str(item.get("target", "")).strip(),
                localizable=bool(item.get("localizable", True)) and bool(str(item.get("target", "")).strip()),
                source=str(item.get("source", "findings")).strip() or "findings",
            )
        )
    return out


async def filter_findings(findings: list[Finding]) -> list[Finding]:
    """Second pass: drop localizable candidates that have nothing focal to segment.

    Mutates each dropped finding in place (``localizable=False`` + ``skip_reason``) and returns the
    list of the ones that were dropped (for logging). Candidates not covered by the model reply are
    kept (fail-open, so we never silently lose a real finding).
    """
    from claude_agent_sdk import AssistantMessage, ClaudeAgentOptions, TextBlock, query

    candidates = [f for f in findings if f.localizable]
    if not candidates:
        return []

    listing = "\n".join(f'{f.id}: "{f.sentence}"  (proposed target: {f.target})' for f in candidates)
    prompt = f"Candidate findings:\n{listing}\n\nReturn the JSON array now."
    options = ClaudeAgentOptions(
        model=FILTER_MODEL,
        system_prompt=_FILTER_SYSTEM,
        allowed_tools=[],
        setting_sources=[],
        permission_mode="dontAsk",
    )

    chunks: list[str] = []
    async for msg in query(prompt=prompt, options=options):
        if isinstance(msg, AssistantMessage):
            for block in msg.content:
                if isinstance(block, TextBlock):
                    chunks.append(block.text)
    verdicts = {str(v.get("id", "")): v for v in _extract_json_array("".join(chunks))}
    by_id = {f.id: f for f in findings}

    dropped: list[Finding] = []
    # Pass 1: drop candidates with nothing focal to segment.
    for f in candidates:
        v = verdicts.get(f.id)
        if v is not None and not bool(v.get("segmentable", True)):
            f.localizable = False
            f.skip_reason = str(v.get("reason", "")).strip() or "not a segmentable finding"
            dropped.append(f)
    # Pass 2: among the survivors, collapse duplicates onto the earliest kept representative, so the
    # same lesion is segmented only once. The duplicate sentence stays visible but greyed.
    for f in candidates:
        if not f.localizable:
            continue
        v = verdicts.get(f.id) or {}
        rep_id = str(v.get("duplicate_of", "")).strip()
        rep = by_id.get(rep_id)
        if rep is not None and rep.id != f.id and rep.localizable:
            # Code guard: never collapse a broader finding into a narrower one (e.g. "both lungs"
            # into "left upper lobe") — that would drop real coverage. Keep both in that case.
            if _is_broader(f.sentence, rep.sentence):
                continue
            f.localizable = False
            f.duplicate_of = rep.id            # link this restatement to the finding it duplicates
            f.skip_reason = f"duplicate of {rep.id} ({rep.target})"
            dropped.append(f)
    return dropped
