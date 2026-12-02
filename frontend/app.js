// Visual Report frontend: upload a CT + a report FILE (or pick a demo), poll the backend, and show
// the report next to the image. Hovering a report sentence lights up its segmented region and jumps
// the view to it; clicking in the image highlights the matching sentence. NiiVue 0.69 (same as the
// nnInteractive web demo); coords.js maps centroids to the right voxel.

import { Niivue } from "./vendor/niivue-0.69.0.esm.js";
import { workspaceFrac } from "./coords.js?rev=2";

const $ = (id) => document.getElementById(id);
const body = () => $("report-body");

// Cache-bust for the per-job data volumes. The image/instances/bbox/gt URLs carry an `immutable`
// cache header (big files, cached across sessions), but their CONTENT changed once when the display
// grid was reverted from a half-res copy to full-res. Under `immutable` a browser would otherwise keep
// the stale half-res image forever and place the crosshair at 2x the right in-plane position. Bump REV
// whenever a job's rendered volumes change meaning, to force every client to refetch.
const REV = "2";

let nv, volImage = null, volObjects = null;
let RESULTS = [], byLabel = new Map();
let activeId = null;
let jobToken = 0;        // only the latest run updates the UI
let pendingDemo = null;  // a loaded demo case (volume is server-side); null => use uploaded files
let baseJob = null;      // job id whose base CT is already shown (so we load it only once)
let shownCount = 0;      // how many streamed results are already drawn into the overlay
let viewerReady;         // resolves once nv.attachToCanvas() has finished (guards early loads)
let curJob = null;       // job currently shown in the viewer
let overlayMode = "seg"; // "seg" (filled masks) | "bbox" (hollow boxes, see underneath)
let LESIONS = new Map(); // label_value -> [ {centroid,bbox,voxels}, ... ] connected components
let cycleIdx = new Map();// label_value -> which lesion of that finding we last jumped to
let gtOn = false;        // ground-truth overlay (green) shown on top of the prediction
let hasGt = false;       // current job is a GT case (has a ground-truth mask)
let GT_MAP = {};         // {label-value -> GT sentence} for the current GT job
let VALIDATION = null;   // {per_result, missed, summary} from /jobs/{id}/validation
let lastFindings = [], lastResults = [], lastStatus = "";  // remembered for re-render after validation

// GREEN-FREE prediction palette (mirrors the backend). Green is reserved for the ground-truth
// overlay, so predictions are recoloured by index here — this also fixes older saved runs whose
// stored colours still include green.
const FRONT_PALETTE = [
  "#e6194B", "#4363d8", "#f58231", "#911eb4", "#42d4f4",
  "#f032e6", "#fabed4", "#dcbeff", "#9A6324", "#fffac8",
  "#800000", "#ffd8b1", "#000075", "#a9a9a9", "#ffe119",
  "#ff6e40", "#6a5acd", "#d4006a", "#b8860b", "#5b8dff",
];
// Assign the green-free colour by position and set the lookup maps (one place for all call sites).
function setResults(results) {
  results.forEach((r, i) => { r.color = FRONT_PALETTE[i % FRONT_PALETTE.length]; });
  RESULTS = results;
  byLabel = new Map(results.map((r) => [r.label_value, r]));
}

function hexRgb(hex) {
  const h = hex.replace("#", "");
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}
function setStatus(s) { $("status").textContent = s; }
// The #empty overlay sits over the viewer canvas: a placeholder when idle, a loading note while the
// scan uploads (see ensureBase). showEmpty takes HTML so the loading note can be richer than plain text.
function showEmpty(html) { const e = $("empty"); if (!e) return; e.innerHTML = html; e.style.display = "flex"; }
function hideEmpty() { const e = $("empty"); if (e) e.style.display = "none"; }
function escapeHtml(s) { return (s || "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
const normSent = (s) => (s || "").toLowerCase().replace(/[^a-z0-9 ]/g, "").trim();
// Dice badge markup, colour-coded by overlap quality.
function diceBadge(d) {
  const cls = d >= 0.5 ? "hi" : d >= 0.2 ? "mid" : "lo";
  return `<span class="dice ${cls}">Dice ${d.toFixed(2)}</span>`;
}

async function initViewer() {
  nv = new Niivue({
    backColor: [0, 0, 0, 1], show3Dcrosshair: true, isColorbar: false, loadingText: "",
    dragAndDropEnabled: false, isRadiologicalConvention: true, crosshairColor: [0.27, 0.58, 0.97, 0.9],
  });
  await nv.attachToCanvas($("gl"));
  nv.onLocationChange = onLocation;
  // A mouseenter fires both when the cursor really moves onto a row AND when the list scrolls/reflows
  // under a stationary cursor. Only the first is a real hover; track genuine pointer movement so the
  // hover-jump can tell them apart (see highlight).
  window.addEventListener("pointermove", () => { lastPointerMove = performance.now(); }, { passive: true });
}

// ------------------------------------------------------- report file parsing
async function parseReportFile(file) {
  const text = await file.text();
  if (/\.json$/i.test(file.name)) {
    try {
      const j = JSON.parse(text);
      return {
        clinical: j.clinical ?? j.ClinicalInformation_EN ?? "",
        findings: j.findings ?? j.Findings_EN ?? "",
        impressions: j.impressions ?? j.Impressions_EN ?? "",
      };
    } catch { /* not valid JSON -> treat as plain text */ }
  }
  return { clinical: "", findings: text, impressions: "" };
}

// ------------------------------------------------- left-column view switching
// The left column shows EITHER the upload controls OR the report — swapped in place, so the demo/run
// lists never push the report away from the image. Switching views never touches the viewer (#main),
// so going Back leaves the current CT + overlay on screen untouched.
function showReportView() { $("upload-view").hidden = true; $("report-view").hidden = false; }
function showUploadView() { $("report-view").hidden = true; $("upload-view").hidden = false; }

// ------------------------------------------------- "load example or old case" popup
function openBrowse() { loadDemos(); $("browse-modal").hidden = false; }
function closeBrowse() { $("browse-modal").hidden = true; }

// ------------------------------------------------------------------ pipeline
function setBusy(b) {
  for (const el of [$("go"), $("ct-file"), $("report-file"), $("open-browse")]) el.disabled = b;
  for (const btn of $("demos").children) btn.disabled = b;
}

function setUploadMsg(s) { const el = $("upload-msg"); el.textContent = s || ""; el.hidden = !s; }

async function analyze() {
  const ct = $("ct-file").files[0];
  const rep = $("report-file").files[0];
  const useDemo = pendingDemo && !ct;
  // Validation errors stay in the upload view (that's where the inputs are), so don't switch views yet.
  if (!useDemo) {
    if (!ct) { setUploadMsg("Pick an image volume, or load an example."); return; }
    if (!rep) { setUploadMsg("Pick a report file (.txt or .json)."); return; }
  }
  setUploadMsg("");
  showReportView();  // analysis is starting — swap the left column to the (streaming) report
  const token = ++jobToken;
  baseJob = null; shownCount = 0; activeId = null; RESULTS = []; byLabel = new Map();
  curJob = null; LESIONS = new Map(); cycleIdx = new Map(); resetModeUI();
  setBusy(true);
  try {
    let resp;
    if (useDemo) {
      setStatus("Starting example ...");
      resp = await fetch("/demos/" + pendingDemo, { method: "POST" });
    } else {
      // Show the report text immediately, so it's already next to the image while we segment.
      setStatus("Uploading " + ct.name + " ...");
      const r = await parseReportFile(rep);
      previewReport(r.clinical, r.findings, r.impressions);
      const fd = new FormData();
      fd.append("image", ct);
      fd.append("findings", r.findings);
      fd.append("impressions", r.impressions);
      fd.append("clinical", r.clinical);
      resp = await fetch("/segment", { method: "POST", body: fd });
    }
    const { job_id } = await resp.json();
    poll(job_id, token);
  } catch (e) {
    setStatus("Failed to start: " + e);
    setBusy(false);
  }
}

async function poll(jobId, token) {
  if (token !== jobToken) return;
  let job;
  try { job = await (await fetch("/jobs/" + jobId)).json(); }
  catch (e) { if (token === jobToken) { setStatus("Lost the job: " + e); setBusy(false); } return; }
  if (token !== jobToken) return;

  setGtFromJob(job);
  const findings = job.findings || [], results = job.results || [];
  const nLoc = findings.filter((f) => f.localizable).length;
  const tail = job.log.slice(-1)[0] || "";
  const label = job.status === "segmenting" ? `segmenting ${results.length}/${nLoc}` : job.status;
  setStatus(`[${label}] ${tail}`);
  // Until the split produces findings, keep the preview on screen (don't flash "no findings").
  // Recolour predictions green-free BEFORE rendering the report, so each sentence's swatch matches
  // its overlay region. The stored colour can be green (reserved for the GT overlay); rendering the
  // dots first and recolouring after left the dots green while the overlay used the new colour.
  if (results.length) setResults(results);
  if (findings.length || job.status === "done" || job.status === "error")
    renderReport(findings, results, job.status);

  // Show the CT as soon as the job exists; then overlay each region as it streams in (image stays put).
  if (baseJob !== jobId && results.length === 0) { baseJob = jobId; await ensureBase(jobId); }
  if (token !== jobToken) return;
  if (results.length > shownCount) {
    shownCount = results.length;
    await showOverlay(jobId);
  }
  if (token !== jobToken) return;

  if (job.status === "done") {
    setBusy(false);
    if (results.length) {
      await fetchLesions(jobId); enableViewCtl(true);
      if (hasGt) await fetchValidation(jobId);
    }
  }
  else if (job.status === "error") { setStatus("Error: " + job.message); setBusy(false); }
  else setTimeout(() => poll(jobId, token), 1500);
}

// ------------------------------------------------------- recent runs (reload)
// NOTE: the "Recent cases" list was removed from the popup; these stay as (unused) helpers,
// guarded so they no-op without a #runs element. The /runs endpoint and job files are untouched.
async function loadRuns() {
  const box = $("runs"); if (!box) return;
  let runs = [];
  try { runs = await (await fetch("/runs")).json(); } catch { return; }
  box.innerHTML = "";
  for (const r of runs) {
    const b = document.createElement("button");
    b.className = "demo-btn"; b.dataset.id = r.job_id;
    const when = r.created ? new Date(r.created).toLocaleString() : "";
    b.innerHTML = `${escapeHtml(r.label)}<span class="run-meta">${r.n_results} region(s) · ${escapeHtml(when)}</span>`;
    b.addEventListener("click", () => reloadRun(r.job_id));
    box.appendChild(b);
  }
}

// Reload a finished run straight from the server — no polling, no re-analysis.
async function reloadRun(jobId) {
  closeBrowse(); setUploadMsg(""); showReportView();  // leave the picker, show the report (image loads below)
  const token = ++jobToken;          // stop any in-flight poll loop from this session
  pendingDemo = null;
  for (const btn of $("demos").children) btn.classList.remove("sel");
  { const rb = $("runs"); if (rb) for (const btn of rb.children) btn.classList.toggle("sel", btn.dataset.id === jobId); }
  baseJob = null; shownCount = 0; activeId = null;
  LESIONS = new Map(); cycleIdx = new Map(); resetModeUI();
  setBusy(false);
  setStatus("Loading run …");
  let job;
  try { job = await (await fetch("/jobs/" + jobId)).json(); }
  catch (e) { setStatus("Could not reload run: " + e); return; }
  if (token !== jobToken) return;
  setGtFromJob(job);
  const results = job.results || [];
  try {
    if (results.length) setResults(results);   // recolour green-free BEFORE rendering the dots
    renderReport(job.findings || [], results, job.status);
    if (results.length) {
      shownCount = results.length;
      await showOverlay(jobId);
      await fetchLesions(jobId); enableViewCtl(true);
      if (hasGt) await fetchValidation(jobId);
    } else { baseJob = jobId; await ensureBase(jobId); }
    setStatus(`[reloaded] ${job.label || jobId} — ${results.length} region(s)`);
  } catch (e) {
    setStatus("Reload failed while rendering: " + (e?.message || e));
  }
}

// ---- fast overlay management: load the heavy CT once, then only swap the small overlays ----
// The ~90 MB CT dwarfs the overlays, so we load it a SINGLE time per job and keep it on screen. The
// prediction (instances) and bbox overlays are separate volumes toggled by OPACITY, so Mask<->Box is
// instant and the image never reloads or flickers. bbox and GT are fetched lazily, the first time
// they're actually needed, so a plain reload stays light (image + instances only).
let imgJob = null;                                  // job whose base CT occupies nv.volumes[0]
let instVol = null, bboxVol = null, gtVol = null;   // overlay volume objects (null = not loaded)
let bboxLoading = null;                             // in-flight putBbox promise (dedupes concurrent calls)
let baseLoading = null;                             // {jobId, promise}: in-flight ensureBase

function removeVol(v) { try { nv.removeVolume(v); } catch { /* already gone */ } }

// Load the grayscale CT once. loadVolumes() clears all overlays, so reset the overlay handles with it.
async function ensureBase(jobId) {
  await viewerReady;  // never load volumes before the canvas is attached
  if (imgJob === jobId && nv.volumes.length) return;
  // Dedupe concurrent calls: a demo click can fire ensureBase from several places before the first
  // load resolves (imgJob is only set after loadVolumes). Without this guard each call downloads the
  // whole volume again (the immutable .nii.gz cache used to hide it, but the S3 presigned URL is unique
  // per request, so a double call = a real double download).
  if (baseLoading && baseLoading.jobId === jobId) return baseLoading.promise;
  const run = (async () => {
    // Image volumes are large, so uploading + rendering takes a while on the demo server. Say so,
    // so the blank viewer doesn't look stuck. Kept visible until loadVolumes resolves, then hidden.
    showEmpty('<div class="loading-note"><div class="spin"></div>'
      + '<div><b>Loading the scan…</b><br>Large image volumes take a while to load here. '
      + 'The report on the left is ready to read meanwhile.</div></div>');
    // image.nii (not .nii.gz): the server sends Content-Encoding: gzip so the browser gunzips natively
    // and NiiVue skips its slow main-thread JS gunzip. Same bytes on the wire.
    await nv.loadVolumes([{ url: `/jobs/${jobId}/image.nii?rev=${REV}`, colormap: "gray" }]);
    volImage = nv.volumes[0]; volObjects = null;
    imgJob = jobId; instVol = bboxVol = gtVol = null;
    hideEmpty();
  })();
  baseLoading = { jobId, promise: run };
  try { await run; } finally { if (baseLoading && baseLoading.jobId === jobId) baseLoading = null; }
}

// All overlays are loaded at full volume opacity; what's shown vs. hidden is decided ENTIRELY by each
// overlay's label-LUT alpha (see applyLut). NiiVue takes a label overlay's alpha from its colormap
// LUT, not from volume opacity — so toggling opacity would NOT hide a labelled overlay (that bug made
// the box show on top of the filled mask). Loading at opacity 1 and hiding via a transparent LUT fixes
// both "box always present" and "boxes look filled".
async function putInstances(jobId) {
  if (instVol) { removeVol(instVol); instVol = null; }
  await nv.addVolumeFromUrl({ url: `/jobs/${jobId}/instances.nii.gz?v=${RESULTS.length}&rev=${REV}`, opacity: 1 });
  instVol = nv.volumes[nv.volumes.length - 1];
}
// bbox shells carry the SAME label values as the instances, so the same colour LUT applies. Loaded at
// most once, and lazily (on the first Box toggle) — generating it server-side is slow for a full CT,
// so it must never sit on the critical path to showing the segmentation.
async function putBbox(jobId) {
  if (bboxVol) return;
  if (bboxLoading) return bboxLoading;   // a lazy toggle and a background warm must not double-load
  bboxLoading = nv.addVolumeFromUrl({ url: `/jobs/${jobId}/bbox.nii.gz?rev=${REV}`, opacity: 1 })
    .then(() => { bboxVol = nv.volumes[nv.volumes.length - 1]; applyLut(activeId); })
    .finally(() => { bboxLoading = null; });
  return bboxLoading;
}
// The green ground-truth mask (GT cases only), loaded lazily on the first GT toggle.
async function putGt(jobId) {
  if (gtVol) return;
  await nv.addVolumeFromUrl({ url: `/jobs/${jobId}/gt.nii.gz?rev=${REV}`, opacity: 1 });
  gtVol = nv.volumes[nv.volumes.length - 1];
}

// The VISIBLE prediction overlay is the one click-to-highlight reads under the crosshair.
function bindPredVol() { volObjects = (overlayMode === "bbox" ? bboxVol : instVol) || instVol; }

// Called when new regions have streamed in, or a run is (re)loaded. The instances file is tiny, so the
// segmentation shows right after the image. bbox is NOT preloaded — generating it server-side can take
// ~9 s for a full CT, so it is fetched lazily on the first Box toggle instead of blocking this.
async function showOverlay(jobId) {
  curJob = jobId;
  await ensureBase(jobId);
  await putInstances(jobId);
  $("empty").style.display = "none";
  bindPredVol();
  applyLut(activeId);   // paints the visible overlay, hides the other + GT via their LUT alpha
  nv.drawScene();
}

// A single translucent green for every GT instance label (alpha 0 hides it when GT is off).
function gtLut(on) {
  const a = on ? 150 : 0;
  const lut = { R: [0], G: [0], B: [0], A: [0], I: [0], labels: [""] };
  for (const k of Object.keys(GT_MAP)) {
    lut.R.push(46); lut.G.push(230); lut.B.push(120); lut.A.push(a);
    lut.I.push(Number(k)); lut.labels.push("GT");
  }
  if (lut.I.length === 1) { lut.R.push(0); lut.G.push(0); lut.B.push(0); lut.A.push(0); lut.I.push(1); lut.labels.push(""); }
  return lut;
}

// Connected-component geometry per finding, so clicking a sentence can cycle between its lesions.
async function fetchLesions(jobId) {
  try {
    const raw = await (await fetch(`/jobs/${jobId}/lesions`)).json();
    LESIONS = new Map(Object.entries(raw).map(([k, v]) => [Number(k), v]));
  } catch { LESIONS = new Map(); }
}

function enableViewCtl(on) { const el = $("viewctl"); if (el) el.hidden = !on; }
// The GT toggle button only appears for ground-truth cases.
function updateGtButton() { $("mode-gt").hidden = !hasGt; }
// GT validation UI is disabled in the viewer: we keep the GT map for reference but never surface
// it. Forcing hasGt=false hides the GT toggle, skips the validation fetch, and (with VALIDATION
// staying null) removes the summary banner, the per-sentence Dice / "missed" badges and the green
// GT overlay. The good/bad example chips come from each case's `quality`, not from GT, so they stay.
function setGtFromJob(job) {
  GT_MAP = job.gt || {}; hasGt = false; VALIDATION = null; updateGtButton();
}

// Pull per-finding Dice/IoU for a GT run and show it (summary banner + per-sentence badges).
async function fetchValidation(jobId) {
  try { VALIDATION = await (await fetch(`/jobs/${jobId}/validation`)).json(); }
  catch { VALIDATION = null; return; }
  renderGtSummary();
  renderReport(lastFindings, lastResults, lastStatus);  // re-render so Dice badges appear
}
function renderGtSummary() {
  const el = $("gt-summary");
  if (!VALIDATION?.summary) { el.hidden = true; return; }
  const s = VALIDATION.summary;
  el.innerHTML = `Ground truth · <b>mean Dice ${s.mean_dice_all.toFixed(2)}</b> `
    + `<span class="sub">(${s.detected}/${s.total_gt} findings localized`
    + (s.detected ? `; Dice ${s.mean_dice_detected.toFixed(2)} over those` : "")
    + `). Toggle <b>GT</b> (green) to see the reference mask.</span>`;
  el.hidden = false;
}

// Switch the prediction overlay between filled masks and bounding boxes. Instant: just flip opacities
// (the base CT and both overlays are already loaded). bbox is fetched once, lazily, on first use.
async function setMode(m) {
  if (m === overlayMode) return;
  overlayMode = m;
  $("mode-seg").classList.toggle("sel", m === "seg");
  $("mode-box").classList.toggle("sel", m === "bbox");
  if (m === "bbox" && !bboxVol && curJob && RESULTS.length) await putBbox(curJob);  // first time only
  bindPredVol(); applyLut(activeId);   // applyLut repaints the visible overlay and hides the other
}
// Toggle the green ground-truth overlay on/off (independent of Mask/Box). Also opacity-only.
async function toggleGt() {
  if (!hasGt) return;
  gtOn = !gtOn;
  $("mode-gt").classList.toggle("sel", gtOn);
  if (gtOn && !gtVol && curJob) await putGt(curJob);  // lazy-load the GT mask on first use
  applyLut(activeId);   // repaint: GT alpha on/off, prediction unchanged
}
// Back to filled-mask mode, GT off, toggle hidden (used when a new run starts).
function resetModeUI() {
  overlayMode = "seg"; gtOn = false; hasGt = false; GT_MAP = {}; VALIDATION = null;
  $("mode-seg").classList.add("sel"); $("mode-box").classList.remove("sel");
  $("mode-gt").classList.remove("sel"); $("mode-gt").hidden = true;
  $("gt-summary").hidden = true;
  enableViewCtl(false);
}

// ----------------------------------------------------------- label colouring
// Prediction LUT. Filled masks are translucent so you see the anatomy through them; box outlines are
// thin, so they get a higher alpha to stay visible. soloId raises one finding and dims the rest.
function buildLut(soloId, isBox = false) {
  const base = isBox ? 235 : 110, hi = isBox ? 255 : 210, dim = isBox ? 110 : 30;
  const lut = { R: [0], G: [0], B: [0], A: [0], I: [0], labels: [""] };
  for (const r of RESULTS) {
    const [R, G, B] = hexRgb(r.color);
    const a = soloId == null ? base : (r.label_value === soloId ? hi : dim);
    lut.R.push(R); lut.G.push(G); lut.B.push(B); lut.A.push(a);
    lut.I.push(r.label_value); lut.labels.push(r.target);
  }
  if (lut.I.length === 1) { lut.R.push(0); lut.G.push(0); lut.B.push(0); lut.A.push(0); lut.I.push(1); lut.labels.push(""); }
  return lut;
}
// A fully transparent LUT over the current labels, to hide the prediction overlay that isn't active.
function hiddenLut() {
  const lut = { R: [0], G: [0], B: [0], A: [0], I: [0], labels: [""] };
  for (const r of RESULTS) { lut.R.push(0); lut.G.push(0); lut.B.push(0); lut.A.push(0); lut.I.push(r.label_value); lut.labels.push(""); }
  if (lut.I.length === 1) { lut.R.push(0); lut.G.push(0); lut.B.push(0); lut.A.push(0); lut.I.push(1); lut.labels.push(""); }
  return lut;
}
// Repaint every overlay for the current mode: the visible prediction overlay is coloured (soloId
// highlights one finding), the inactive prediction overlay is hidden, and GT shows green only when on.
// Visibility lives entirely in the LUT alpha, so Mask<->Box and GT toggles never reload a volume.
function applyLut(soloId) {
  const show = overlayMode === "bbox" ? bboxVol : instVol;
  const hide = overlayMode === "bbox" ? instVol : bboxVol;
  if (show) show.setColormapLabel(buildLut(soloId, overlayMode === "bbox"));
  if (hide) hide.setColormapLabel(hiddenLut());
  if (gtVol) gtVol.setColormapLabel(gtLut(gtOn && hasGt));
  nv.updateGLVolume();
  nv.drawScene();
}
function jumpTo(result) {
  // Prefer a seed (a voxel guaranteed INSIDE the lesion) over the centroid (the voxel mean, which
  // for a bilateral / concave finding lands between the parts, on top of another finding's region —
  // that was the "jumps to the wrong colour" bug). Fall back to centroid for older cached data.
  const target = result?.seed || result?.centroid;
  if (!volImage || !target) return;
  // The backend emits seed/centroid in NIfTI array order [i, j, k] (np.argwhere order). workspaceFrac
  // expects the "workspace" index [axis0, axis1, axis2] = REVERSED NIfTI = [k, j, i] (see coords.js),
  // so reverse here. Without this the crosshair swapped the i and k axes and landed 10-30 cm away.
  const p = [target[2], target[1], target[0]].map((v) => Math.round(v));
  lastProgJump = performance.now();  // mark so onLocation ignores the echo this drawScene fires
  nv.scene.crosshairPos = workspaceFrac(volImage, p);
  nv.drawScene();
  // Deliberately NOT calling nv.createOnLocationChange() here: a *programmatic* jump must not feed
  // back into onLocation(), which reads the label under the crosshair and would re-highlight a
  // DIFFERENT finding whenever a whole-object centroid lands inside another finding's region
  // (bilateral / irregular / multi-lesion cases) — that was the "jumps to other colours" bug.
}

// ------------------------------------------------------- report rendering/UI
const SECTIONS = [["findings", "Findings"], ["impressions", "Impressions"]];

// Plain preview of a report (before analysis), so it already sits next to the image.
function previewReport(c, f, i) {
  const el = body(); el.innerHTML = "";
  const add = (label, text) => {
    if (!text || !text.trim()) return;
    const h = document.createElement("div"); h.className = "rsec-head"; h.textContent = label; el.appendChild(h);
    const p = document.createElement("div"); p.className = "sentence skip"; p.textContent = text.trim(); el.appendChild(p);
  };
  add("Clinical information", c); add("Findings", f); add("Impressions", i);
  if (!el.children.length) el.innerHTML = '<div class="empty-report">No report text.</div>';
}

// Interactive report: one row per extracted sentence; localizable ones link to a segmentation.
function renderReport(findings, results, status) {
  lastFindings = findings; lastResults = results; lastStatus = status;
  const resById = new Map(results.map((r) => [r.id, r]));
  // GT findings the model never produced a region for (shown as "missed"), keyed by sentence.
  const missedBySentence = new Map(
    (VALIDATION?.missed || []).map((m) => [normSent(m.gt_sentence), m]));
  const el = body(); el.innerHTML = "";
  for (const [src, label] of SECTIONS) {
    const items = findings.filter((f) => (f.source || "findings") === src);
    if (!items.length) continue;
    const h = document.createElement("div"); h.className = "rsec-head"; h.textContent = label; el.appendChild(h);
    for (const f of items) {
      const own = resById.get(f.id);
      // A duplicate restates a finding segmented elsewhere: link it to THAT finding's region. Prefer
      // the structured id; fall back to parsing older saved runs' skip_reason ("duplicate of f3 ...").
      const dupId = f.duplicate_of || (f.skip_reason.match(/^duplicate of (f\d+)/)?.[1]) || "";
      const dupRes = (!own && dupId) ? resById.get(dupId) : null;
      const res = own || dupRes;          // the segmentation this row links to (own, or the original's)
      const isDup = !own && !!dupRes;
      // A localizable finding with no result is still being worked on until the job is done; once
      // done, no result means the agent genuinely could not find it in the image.
      const pending = !res && f.localizable && !f.skip_reason && status !== "done" && status !== "error";
      const notFound = !res && f.localizable && !f.skip_reason && (status === "done" || status === "error");
      const row = document.createElement("div");
      // notFound (localizable, attempted, but the agent produced no region) gets its own un-greyed row
      // with a "!" marker — it's a real finding we couldn't place, not a non-localizable line.
      row.className = "sentence" + (res ? (isDup ? " loc dup" : " loc")
        : pending ? " pending" : notFound ? " notfound" : " skip");
      row.dataset.label = res ? res.label_value : "";
      const dot = res ? `<span class="swatch" style="background:${res.color}"></span>`
        : notFound ? `<span class="warn-icon" title="not localized in image">!</span>`
        : `<span class="swatch none"></span>`;
      const missed = !res && missedBySentence.get(normSent(f.sentence));
      let note = "";
      if (isDup) note = `same region as "${dupRes.target}" above`;
      else if (!res && f.skip_reason) note = "skipped: " + f.skip_reason;
      else if (missed) note = `missed — ground truth present (${missed.gt_voxels.toLocaleString()} vox)`;
      else if (notFound) note = "not localized in image";
      else if (pending) note = "locating …";
      // Catch-all: a non-localizable finding (normal structure, negation, technique line) with no
      // stored reason. Every sentence without a segmentation must say why — never leave this blank.
      else if (!res) note = "not a localizable finding";
      const reason = note ? `<span class="skip-reason">${escapeHtml(note)}</span>` : "";
      // Per-sentence badge: "duplicate" for a restatement, else Dice (GT cases) or a missed marker.
      const pr = own && VALIDATION?.per_result?.[f.id];
      const badge = isDup ? '<span class="dice dup">duplicate</span>'
        : (pr && pr.gt_label != null) ? diceBadge(pr.dice)
        : (missed ? '<span class="dice miss">missed</span>' : "");
      row.innerHTML = `${dot}<span>${escapeHtml(f.sentence)}${badge}${reason}</span>`;
      if (note) row.title = note;  // native tooltip fallback for the hover reveal
      if (res) {
        row.addEventListener("mouseenter", () => highlight(res.label_value, false));
        row.addEventListener("mouseleave", () => { if (activeId === null) applyLut(null); });
        row.addEventListener("click", () => cycleLesion(res.label_value));
      }
      el.appendChild(row);
    }
  }
  if (!el.children.length) el.innerHTML = '<div class="empty-report">No findings extracted from the report.</div>';
}

// The per-component seeds live in LESIONS, fetched async after a run loads. A sentence row becomes
// clickable as soon as the report renders, so a fast click can land BEFORE that fetch resolves. Jumping
// then would fall back to the whole-object centroid (which for an off-centre / multifocal finding sits
// outside the lesion) — the "first click didn't work, then it did" bug. Guarantee the seeds first.
async function ensureLesions() {
  if (LESIONS.size === 0 && curJob) { try { await fetchLesions(curJob); } catch { /* keep going */ } }
}

// Every hover and click requests a jump; because loading the seeds is async, an earlier request can
// resolve AFTER a later one and overwrite the crosshair with a stale target (hovering several sentences
// while reading, then clicking one, could land on a hovered one). A monotonic token makes only the most
// recent request apply — the deterministic fix for "the jump went to the wrong/previous finding".
let jumpSeq = 0;
let lastPointerMove = 0;  // timestamp of the last real pointer movement (see the pointermove listener)

function highlight(labelValue, sticky) {
  if (!byLabel.has(labelValue)) return;
  if (sticky) activeId = activeId === labelValue ? null : labelValue;
  const solo = sticky ? activeId : labelValue;
  applyLut(solo);
  // Jump on a sticky (click) action, or on a REAL hover (the cursor moved onto this row just now). Do
  // NOT jump for a mouseenter synthesized by the list reflowing/scrolling under a stationary cursor
  // after a previous jump — that made the crosshair hop to whichever finding slid under the mouse.
  if (solo != null && (sticky || performance.now() - lastPointerMove < 150)) jumpToLabel(solo, 0);
  markActiveRow(solo);
}

// Jump to component `idx` of a finding, loading the per-component seeds first if they are not in yet.
async function jumpToLabel(labelValue, idx) {
  const my = ++jumpSeq;
  await ensureLesions();
  if (my !== jumpSeq) return;  // a newer hover/click superseded this jump
  const comps = LESIONS.get(labelValue);
  // Jump to the finding's component seed (lands inside that lesion), not the whole-object centroid —
  // which for a bilateral/multifocal finding sits between the parts.
  jumpTo((comps && comps[idx]) || byLabel.get(labelValue));
}
function markActiveRow(labelValue) {
  for (const row of body().querySelectorAll(".sentence")) {
    row.classList.toggle("active", labelValue != null && row.dataset.label === String(labelValue));
  }
}

// Clicking a sentence: activate it and jump to its first lesion; clicking again cycles to the next
// lesion of that finding (for "multiple nodules" etc.), wrapping around.
async function cycleLesion(labelValue) {
  if (!byLabel.has(labelValue)) return;
  const my = ++jumpSeq;
  await ensureLesions();  // seeds must be in before we count components or jump (see jumpToLabel)
  if (my !== jumpSeq) return;  // a newer hover/click superseded this one
  const comps = LESIONS.get(labelValue) || [];
  if (activeId !== labelValue) {
    activeId = labelValue;
    cycleIdx.set(labelValue, 0);
  } else if (comps.length > 1) {
    cycleIdx.set(labelValue, ((cycleIdx.get(labelValue) ?? 0) + 1) % comps.length);
  }
  const idx = cycleIdx.get(labelValue) ?? 0;
  applyLut(activeId);
  jumpTo(comps[idx] || byLabel.get(labelValue));  // fall back to whole-object centroid
  markActiveRow(activeId);
  const r = byLabel.get(labelValue);
  setStatus(comps.length > 1 ? `${r.target}: lesion ${idx + 1} of ${comps.length}` : (r.target || ""));
}

// Clicking in the image: read the label under the crosshair, highlight its sentence. NiiVue also fires
// this when WE move the crosshair in jumpTo (a sentence click): that echo must be ignored, or its
// scrollIntoView below shifts the report list under a stationary cursor, landing the mouse on another
// row whose mouseenter then re-jumps to the wrong finding (the "click jumped to the wrong lesion" bug).
let lastProgJump = 0;
function onLocation(loc) {
  if (performance.now() - lastProgJump < 300) return;  // echo of a programmatic jump, not a user click
  if (!volObjects || !loc.values?.length) return;
  const objIdx = nv.volumes.indexOf(volObjects);
  const id = objIdx >= 0 ? Math.round(loc.values[objIdx]?.value ?? 0) : 0;
  if (id && byLabel.has(id)) {
    applyLut(id);
    markActiveRow(id);
    body().querySelector(`.sentence[data-label="${id}"]`)?.scrollIntoView({ block: "nearest" });
  }
}

// ------------------------------------------------------------------ demos
async function loadDemos() {
  let demos = [];
  try { demos = await (await fetch("/demos")).json(); } catch { return; }
  const box = $("demos");
  box.innerHTML = "";
  if (!demos.length) { box.innerHTML = '<div class="or">no demo cases staged</div>'; return; }
  for (const d of demos) {
    const b = document.createElement("button");
    b.className = "demo-btn"; b.dataset.id = d.id;
    const tags = [];
    // Quality tag (curated showcase cases only): is this a GOOD or BAD grounding example?
    if (d.quality === "good")
      tags.push('<span class="ex-tag good" title="Grounds well vs. the ground truth">✓ good example</span>');
    else if (d.quality === "bad")
      tags.push('<span class="ex-tag bad" title="Fails vs. the ground truth (missed / over-segmented)">✗ bad example</span>');
    // Run tag: reload an existing result (instant) or start a fresh pipeline run.
    tags.push(d.has_run
      ? '<span class="ex-tag ready" title="Already computed — reloads instantly">✓ ready · instant</span>'
      : '<span class="ex-tag needs" title="No saved run yet — clicking runs the pipeline (needs the LLM + GPU)">⟳ needs run</span>');
    b.innerHTML = `<span class="ex-ttl">${escapeHtml(d.title || d.id)}</span><span class="ex-tags">${tags.join("")}</span>`;
    b.addEventListener("click", () => loadDemo(d));
    box.appendChild(b);
  }
}
// Picking an example from the popup runs it straight away: show its report, then start the pipeline.
function loadDemo(d) {
  pendingDemo = d.id;
  $("ct-file").value = ""; $("report-file").value = "";
  for (const btn of $("demos").children) btn.classList.toggle("sel", btn.dataset.id === d.id);
  previewReport(d.clinical, d.findings, d.impressions);
  closeBrowse();
  analyze();  // auto-run (switches to the report view and streams the findings in)
}
function onUploadPicked() {
  if ($("ct-file").files.length || $("report-file").files.length) {
    pendingDemo = null;
    setUploadMsg("");
    for (const btn of $("demos").children) btn.classList.remove("sel");
  }
}

$("go").addEventListener("click", analyze);
$("ct-file").addEventListener("change", onUploadPicked);
$("report-file").addEventListener("change", onUploadPicked);
$("open-browse").addEventListener("click", openBrowse);
$("browse-close").addEventListener("click", closeBrowse);
$("back").addEventListener("click", showUploadView);   // image/overlay stays; only the left column swaps
// Click the dark backdrop (outside the card) to dismiss the popup.
$("browse-modal").addEventListener("click", (e) => { if (e.target === $("browse-modal")) closeBrowse(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeBrowse(); });
$("mode-seg").addEventListener("click", () => setMode("seg"));
$("mode-box").addEventListener("click", () => setMode("bbox"));
$("mode-gt").addEventListener("click", toggleGt);
viewerReady = initViewer();
loadDemos();

// Demo banner: only when the backend reports demo mode (public read-only deployment, no GPU). It
// tells visitors the pipeline here is cached examples only and points them to GitHub to self-host
// the full upload+GPU version. On the workstation / full GPU host /config.demo is false -> no banner.
async function initDemoBanner() {
  try {
    const c = await (await fetch("/config")).json();
    if (!c?.demo) return;
    const link = c.github
      ? `<a href="${escapeHtml(c.github)}" target="_blank" rel="noopener">self-host from GitHub →</a>`
      : "see the GitHub repo to self-host the full version";
    $("demo-banner").innerHTML =
      `⚠ Demo mode — cached examples only, no live GPU backend. `
      + `To run the full pipeline on your own scans, ${link}`;
    $("demo-banner").hidden = false;
    document.body.classList.add("demo");
  } catch { /* no /config → not a demo deployment, leave banner hidden */ }
}
initDemoBanner();
