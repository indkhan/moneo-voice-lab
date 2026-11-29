"use strict";

const el = (id) => document.getElementById(id);
const player = el("player");
const filters = ["split", "status", "recording", "risk"].map(el);
const seen = new Set();
const variantLabels = {plain: "Whisper · plain", hinted: "Whisper · finance hints", parakeet: "Parakeet"};
let clips = [], visible = [], rate = 16000, selected = null;
let busy = false, blobUrl = null, request = null, pcm = null;
let appliedFilters = [];

function notice(message, error = false) {
  el("notice").textContent = message;
  el("notice").classList.toggle("error", error);
}

function time(sample) {
  const tenth = Math.round(sample / rate * 10);
  return Math.floor(tenth / 600) + ":" + String(Math.floor(tenth / 10) % 60).padStart(2, "0") + "." + tenth % 10;
}

function dirty() {
  if (!selected) return false;
  return el("reference").value !== (selected.review?.text ?? "") ||
    el("kind").value !== (selected.review?.kind ?? "unspecified");
}

function allowChange() {
  return !busy && (!dirty() || window.confirm("Discard the unsaved changes to this clip?"));
}

function refreshQueue() {
  const status = c => c.review?.status ?? "pending";
  visible = clips.filter(c => (!el("split").value || c.split === el("split").value) &&
    (!el("recording").value || c.recording === el("recording").value) &&
    (!el("status").value || status(c) === el("status").value) &&
    (!el("risk").value || c.flags.includes(el("risk").value) || (el("risk").value === "script" && c.candidate)));
  const fragment = document.createDocumentFragment();
  for (const c of visible) {
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("aria-current", String(c === selected));
    const title = document.createElement("span");
    title.textContent = "Clip " + c.index;
    const at = document.createElement("span");
    at.className = "time";
    at.textContent = time(c.start);
    const detail = document.createElement("small");
    detail.textContent = c.file + " · " + status(c);
    b.append(title, at, detail);
    b.onclick = () => { if (c !== selected && allowChange()) select(c); };
    fragment.append(b);
  }
  el("queue").replaceChildren(fragment);
  el("count").textContent = visible.length;
  const reviewed = clips.filter(c => status(c) !== "pending").length;
  el("progress-text").textContent = reviewed + " of " + clips.length + " clips reviewed";
  el("progress").max = clips.length || 1;
  el("progress").value = reviewed;
}

function drawWave() {
  const canvas = el("wave");
  const width = canvas.clientWidth;
  if (!width) return;
  const ratio = window.devicePixelRatio || 1;
  const height = canvas.clientHeight;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  ctx.fillStyle = "#a7bcb1";
  ctx.fillRect(0, height / 2, width, 1);
  if (!pcm) return;
  const inContext = el("context").checked;
  const offset = inContext ? Math.min(3 * rate, selected.start) : 0;
  const bands = Math.ceil(width / 3);
  for (let i = 0; i < bands; i++) {
    const start = Math.floor(i * pcm.length / bands);
    const end = Math.floor((i + 1) * pcm.length / bands);
    let peak = 0;
    for (let s = start; s < end; s++) peak = Math.max(peak, Math.abs(pcm[s]));
    const h = Math.max(1, peak * height);
    ctx.fillStyle = start < offset || start >= offset + selected.end - selected.start ? "#92a69d" : "#246c59";
    ctx.fillRect(i * 3, (height - h) / 2, 2, h);
  }
}

function clearAudio() {
  request?.abort();
  player.pause();
  player.removeAttribute("src");
  player.load();
  if (blobUrl) URL.revokeObjectURL(blobUrl);
  blobUrl = null;
  pcm = null;
  drawWave();
}

async function loadAudio() {
  clearAudio();
  const controller = new AbortController();
  request = controller;
  el("audio-status").textContent = "";
  try {
    const query = new URLSearchParams({id: selected.id, context: el("context").checked ? "1" : "0"});
    const response = await fetch("/api/audio?" + query, {signal: controller.signal});
    if (!response.ok) throw Error("Could not open the prepared WAV.");
    const bytes = await response.arrayBuffer();
    if (controller.signal.aborted) return;
    blobUrl = URL.createObjectURL(new Blob([bytes], {type: "audio/wav"}));
    player.src = blobUrl;
    const decoded = await new OfflineAudioContext(1, 1, rate).decodeAudioData(bytes);
    if (controller.signal.aborted) return;
    pcm = decoded.getChannelData(0);
    drawWave();
    if (el("context").checked) el("audio-status").textContent = "The green waveform marks the clip to transcribe.";
  } catch (error) {
    if (!controller.signal.aborted) el("audio-status").textContent = error.message;
  }
}

function line(label, text) {
  const dt = document.createElement("dt"), dd = document.createElement("dd");
  dt.textContent = label;
  dd.textContent = text;
  el("models").append(dt, dd);
}

function select(c) {
  selected = c ?? null;
  refreshQueue();
  el("empty").hidden = !!c;
  el("detail").hidden = !c;
  if (!c) { clearAudio(); return; }
  el("source").textContent = [c.speaker, c.split, c.file].join("  /  ");
  el("clip-title").textContent = "Clip " + c.index;
  el("badge").textContent = c.review?.status ?? "pending";
  el("timecode").textContent = time(c.start) + " – " + time(c.end);
  el("comparison").open = false;
  el("models").replaceChildren();
  for (const [variant, text] of Object.entries(c.hypotheses)) line(variantLabels[variant] ?? variant, text || "(empty)");
  if (c.candidate) line("Possible script passage · " + c.candidate.prompt_id, c.candidate.text);
  if (!el("models").childElementCount) line("Model output", "No hypotheses available for this clip.");
  el("reference").value = c.review?.text ?? "";
  el("kind").value = c.review?.kind ?? "unspecified";
  el("context").checked = false;
  el("verify").disabled = !el("reference").value.trim();
  loadAudio();
}

function currentFilters() {
  return filters.map(input => input.value);
}

for (const input of filters) {
  input.onchange = () => {
    if (!allowChange()) {
      filters.forEach((element, i) => { element.value = appliedFilters[i]; });
      return;
    }
    appliedFilters = currentFilters();
    refreshQueue();
    if (!visible.includes(selected)) select(visible[0]);
  };
}

async function save(status) {
  if (busy || !selected || (status === "verified" && !el("reference").value.trim())) return;
  busy = true;
  el("detail").inert = true;
  try {
    const response = await fetch("/api/review", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        id: selected.id, status, text: el("reference").value, kind: el("kind").value,
        saw_models: seen.has(selected.id) || !!selected.review?.saw_models,
        revision: selected.review?.revision ?? 0
      })
    });
    const result = await response.json();
    if (!response.ok) throw Error(result.error);
    const previousIndex = visible.indexOf(selected);
    selected.review = result;
    refreshQueue();
    notice("Saved clip " + selected.index + " as " + status + ".");
    const next = visible.includes(selected) ? visible[visible.indexOf(selected) + 1] : visible[previousIndex];
    if (status !== "pending" && next) select(next);
    else select(visible.includes(selected) ? selected : visible.at(-1));
    el("queue").querySelector('[aria-current="true"]')?.scrollIntoView({block: "nearest"});
  } catch (error) {
    notice(error.message, true);
  } finally {
    busy = false;
    el("detail").inert = false;
  }
}

el("reference").oninput = () => { el("verify").disabled = !el("reference").value.trim(); };
el("context").onchange = loadAudio;
el("comparison").ontoggle = () => {
  if (el("comparison").open && selected && Object.keys(selected.hypotheses).length) seen.add(selected.id);
};
el("verify").onclick = () => save("verified");
el("draft").onclick = () => save("pending");
el("exclude").onclick = () => save("excluded");
new ResizeObserver(drawWave).observe(el("wave"));
window.addEventListener("beforeunload", event => {
  if (dirty()) { event.preventDefault(); event.returnValue = ""; }
});

async function init() {
  const response = await fetch("/api/session");
  if (!response.ok) throw Error("Could not load the corpus manifest.");
  const session = await response.json();
  clips = session.clips;
  rate = session.rate;
  for (const value of session.kinds) el("kind").add(new Option(value, value));
  for (const value of new Set(clips.map(c => c.split))) el("split").add(new Option(value, value));
  for (const [id, c] of new Map(clips.map(c => [c.recording, c]))) {
    el("recording").add(new Option(c.speaker + " / " + c.file, id));
  }
  appliedFilters = currentFilters();
  select(clips.find(c => !c.review || c.review.status === "pending") ?? clips[0]);
}
init().catch(error => notice(error.message, true));
