// A böngészős felület: modell betöltése, generálás tokenenként, a jelöltek megjelenítése.
// A számolás a fő szálon fut; minden token után visszaadjuk a vezérlést a böngészőnek (await), hogy
// a szöveg és a panel frissülhessen, és a Leállítás gomb is működjön.

import { AttentionView, intensity } from "./attention.ts";
import { Generator } from "./generate.ts";
import { GPT, type Manifest } from "./model.ts";
import { plainText } from "./plain.ts";
import { mulberry32, sample, samplingProbs, topCandidates } from "./sampling.ts";
import { type Tokenizer, tokenizerFromData } from "./tokenizer.ts";

interface IndexEntry {
  name: string;
  tokenizer: string;
  vocab_size: number;
  params: number;
  val_sliding_char?: number;
}

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const ui = {
  model: $<HTMLSelectElement>("model"),
  modelInfo: $("model-info"),
  prompt: $<HTMLTextAreaElement>("prompt"),
  temperature: $<HTMLInputElement>("temperature"),
  topk: $<HTMLInputElement>("topk"),
  topp: $<HTMLInputElement>("topp"),
  length: $<HTMLInputElement>("length"),
  seed: $<HTMLInputElement>("seed"),
  dice: $<HTMLButtonElement>("dice"),
  plain: $<HTMLInputElement>("plain"),
  showTokens: $<HTMLInputElement>("show-tokens"),
  start: $<HTMLButtonElement>("start"),
  stop: $<HTMLButtonElement>("stop"),
  stats: $("stats"),
  output: $("output"),
  explainHead: $("explain-head"),
  candidates: $<HTMLTableSectionElement>("candidates").querySelector("tbody")!,
  attnHead: $("attn-head"),
  attnGrid: $("attn-grid"),
  attnText: $<HTMLInputElement>("attn-text"),
};

let model: GPT | null = null;
let tok: Tokenizer | null = null;
let running = false;
let promptText = "";
let pieces: string[] = []; // a generált tokenek szövege, sorrendben
let promptTokens: string[] = []; // a kezdőszöveg tokenjei (a figyelemtérképhez tokenenként jelenítjük meg)
let attention: AttentionView | null = null;
let viewStep: number | null = null; // a visszanézett lépés (egér a token fölött); null = a legutolsó
const allToken = (i: number) => (i < promptTokens.length ? promptTokens[i] : pieces[i - promptTokens.length]) ?? "";

const show = (s: string) => s.replaceAll(" ", "␣").replaceAll("\n", "↵");
// Magyar számformátum (tizedesvessző).
const num = (x: number, digits: number) =>
  x.toLocaleString("hu-HU", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const pct = (p: number) => (p > 0 && p < 0.0001 ? "< 0,01" : num(p * 100, p < 0.001 ? 2 : 1)) + "%";

// --- Csúszkák kijelzése -------------------------------------------------------------------------
function syncOutputs(): void {
  const t = Number(ui.temperature.value);
  $("temperature-out").textContent = t === 0 ? "0 (mohó)" : num(t, 2);
  const k = Number(ui.topk.value);
  $("topk-out").textContent = k === 0 ? "ki" : String(k);
  const p = Number(ui.topp.value);
  $("topp-out").textContent = p >= 1 ? "ki" : num(p, 2);
  $("length-out").textContent = ui.length.value;
}
for (const el of [ui.temperature, ui.topk, ui.topp, ui.length]) el.addEventListener("input", syncOutputs);
ui.dice.addEventListener("click", () => (ui.seed.value = String(Math.floor(Math.random() * 1e6))));
ui.plain.addEventListener("change", render);
ui.showTokens.addEventListener("change", render);
ui.attnText.addEventListener("change", render);
syncOutputs();

// --- Modell betöltése -----------------------------------------------------------------------------
async function fetchWithProgress(url: string, onProgress: (loaded: number, total: number) => void): Promise<ArrayBuffer> {
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`${url}: ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    onProgress(loaded, total);
  }
  const out = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out.buffer;
}

async function loadModel(name: string): Promise<void> {
  model = null;
  ui.start.disabled = true;
  ui.modelInfo.textContent = "Betöltés…";
  const manifest: Manifest = await (await fetch(`models/${name}/manifest.json`)).json();
  const weights = await fetchWithProgress(`models/${name}/weights.bin`, (loaded, total) => {
    ui.modelInfo.textContent = `Betöltés: ${(loaded / 1e6).toFixed(0)} / ${(total / 1e6).toFixed(0)} MB`;
  });
  model = new GPT(manifest, weights);
  tok = tokenizerFromData(manifest.tokenizer);
  if (attention) attention.reset(model.cfg);
  else attention = new AttentionView(ui.attnGrid, allToken, render, model.cfg);
  promptTokens = [];
  pieces = [];
  viewStep = null;
  ui.attnHead.textContent = "Indítás után itt látszik, hogy a következő token kiszámításakor a figyelőfejek " +
    "melyik korábbi tokenekre figyelnek.";
  render();
  const c = manifest.config;
  const bits = manifest.val_sliding_char ? num(manifest.val_sliding_char / Math.LN2, 2) : "?";
  ui.modelInfo.textContent =
    `${num(manifest.params / 1e6, 1)} M paraméter · ${c.n_layer} réteg × ${c.n_head} fej × ${c.n_embd} · ` +
    `${manifest.tokenizer.type === "char" ? "karakterszint" : "BPE"} (${c.vocab_size} token) · ` +
    `kontextus ${c.block_size} token · ${bits} bit/karakter`;
  ui.start.disabled = false;
}

async function init(): Promise<void> {
  const index: IndexEntry[] = await (await fetch("models/index.json")).json();
  if (index.length === 0) throw new Error("nincs exportált modell");
  // A legjobb (legkisebb csúszóablakos loss) legyen az alapértelmezett.
  index.sort((a, b) => (a.val_sliding_char ?? 9) - (b.val_sliding_char ?? 9));
  for (const m of index) {
    const opt = document.createElement("option");
    opt.value = m.name;
    opt.textContent = `${m.name} (${m.tokenizer === "char" ? "karakter" : `BPE ${m.vocab_size}`})`;
    ui.model.append(opt);
  }
  ui.model.addEventListener("change", () => loadModel(ui.model.value).catch(showError));
  await loadModel(index[0].name);
}

function showError(e: unknown): void {
  ui.modelInfo.textContent = `Hiba: ${e instanceof Error ? e.message : String(e)}`;
  console.error(e);
}

// --- Megjelenítés ---------------------------------------------------------------------------------
function render(): void {
  const out = ui.output;
  out.replaceChildren();
  const stepIndex = viewStep ?? (attention ? attention.steps.length - 1 : -1);
  if (attention && attention.steps[stepIndex] && ui.attnText.checked && !ui.plain.checked) {
    renderAttentionText(out, attention, stepIndex);
  } else if (ui.plain.checked) {
    out.append(plainText(promptText + pieces.join("")));
  } else {
    const p = document.createElement("span");
    p.className = "prompt";
    p.textContent = promptText;
    out.append(p);
    if (ui.showTokens.checked) {
      // Minden token külön dobozban, váltakozó színnel: így látszik, mekkora egységekben ír a modell.
      pieces.forEach((piece, i) => {
        const s = document.createElement("span");
        s.className = i % 2 ? "t1" : "t0";
        s.textContent = piece;
        s.title = show(piece);
        out.append(s);
      });
    } else {
      out.append(pieces.join(""));
    }
  }
  if (running) {
    const c = document.createElement("span");
    c.className = "cursor";
    c.textContent = " ";
    out.append(c);
  }
}

/** A szöveg tokenenként, a kiválasztott fej súlyai szerint színezve, a stepIndex. lépés állapotában. */
function renderAttentionText(out: HTMLElement, view: AttentionView, stepIndex: number): void {
  const step = view.steps[stepIndex];
  const target = promptTokens.length + stepIndex; // az ebben a lépésben kiválasztott token
  const query = target - 1; // ebből a tokenből számolta a modell (ez a kérdező)
  const total = promptTokens.length + pieces.length;
  for (let i = 0; i < total; i++) {
    const span = document.createElement("span");
    span.textContent = allToken(i);
    const classes = ["attn-tok"];
    if (i < promptTokens.length) classes.push("prompt");
    else span.dataset.step = String(i - promptTokens.length);
    if (i >= step.start && i < step.start + step.length) {
      const w = view.weight(step, i - step.start);
      const a = 0.85 * intensity(w);
      if (a >= 0.02) span.style.background = `rgb(var(--attn-rgb) / ${a.toFixed(3)})`;
      if (a > 0.5) classes.push("hot");
      span.title = `súly ${num(w, 3)} (${query - i} pozícióval a kérdező előtt)`;
      if (i === step.start && step.start > 0) classes.push("attn-win");
    } else if (i < step.start) {
      classes.push("attn-outside"); // már kicsúszott az ablakból: erre a lépésre nem lát rá a modell
    }
    if (i === query) classes.push("attn-query");
    if (i === target) classes.push("attn-target");
    span.className = classes.join(" ");
    out.append(span);
  }
  const shown = (s: string) => `„${show(s)}”`;
  ui.attnHead.textContent =
    `${stepIndex + 1}. lépés: ${shown(allToken(query))} után ${shown(allToken(target))} következett · ` +
    `kontextus ${step.length} pozíció · a szövegben: ${view.selectionName()}` +
    (viewStep !== null ? " · visszanézés" : "");
}

function renderCandidates(base: Float64Array, probs: Float64Array, chosen: number, step: number): void {
  if (!tok) return;
  // Bizonytalanság (entrópia, bitben) a modell saját eloszlásán: 0 = biztos, log2(V) = teljesen tanácstalan.
  let entropy = 0;
  for (const p of base) if (p > 0) entropy -= p * Math.log2(p);
  const kept = probs.reduce((n, p) => n + (p > 0 ? 1 : 0), 0);
  ui.explainHead.textContent =
    `${step}. lépés · bizonytalanság ${num(entropy, 2)} bit · jelöltek a húzásnál: ${kept} / ${probs.length}`;
  const top = topCandidates(base, 10);
  if (!top.some((c) => c.id === chosen)) top.push({ id: chosen, p: base[chosen] });
  const max = top[0].p;
  ui.candidates.replaceChildren(
    ...top.map(({ id, p }) => {
      const tr = document.createElement("tr");
      if (id === chosen) tr.className = "chosen";
      const cells = [show(tok!.tokens[id]), pct(p), pct(probs[id])];
      cells.forEach((text, i) => {
        const td = document.createElement("td");
        td.className = i === 0 ? "tok" : "num";
        td.textContent = text;
        tr.append(td);
      });
      const bar = document.createElement("td");
      bar.className = "bar";
      const fill = document.createElement("span");
      fill.style.width = `${(p / max) * 100}%`;
      bar.append(fill);
      tr.append(bar);
      return tr;
    }),
  );
}

// --- Generálás ------------------------------------------------------------------------------------
async function generate(): Promise<void> {
  if (!model || !tok || running) return;
  const prompt = ui.prompt.value.replaceAll("\\n", "\n") || "\n";
  let promptIds: number[];
  try {
    promptIds = tok.encode(prompt);
  } catch (e) {
    ui.stats.textContent = `A kezdőszövegben ${e instanceof Error ? e.message : e}`;
    return;
  }
  const temperature = Number(ui.temperature.value);
  const topK = Number(ui.topk.value);
  const topP = Number(ui.topp.value);
  const length = Number(ui.length.value);
  const random = mulberry32(Number(ui.seed.value) || 0);

  running = true;
  ui.start.disabled = true;
  ui.stop.disabled = false;
  promptText = prompt;
  pieces = [];
  promptTokens = promptIds.map((id) => tok!.tokens[id]);
  viewStep = null;
  attention!.reset(model.cfg);
  const { n_layer, n_head, block_size } = model.cfg;
  const record = new Float32Array(n_layer * n_head * block_size);
  const gen = new Generator(model, promptIds);
  const t0 = performance.now();
  try {
    for (let step = 1; step <= length && running; step++) {
      const logits = gen.nextLogits(record);
      attention!.add(record, gen.contextStart, gen.cache.length);
      const probs = samplingProbs(logits, temperature, topK, topP);
      const id = sample(probs, random);
      gen.push(id);
      pieces.push(tok.tokens[id]);
      render();
      attention!.draw(attention!.steps.length - 1);
      renderCandidates(samplingProbs(logits, 1), probs, id, step);
      const s = (performance.now() - t0) / 1000;
      const chars = pieces.reduce((n, p) => n + p.length, 0);
      ui.stats.textContent = `${step} token · ${chars} karakter · ${(step / s).toFixed(0)} token/s · ` +
        `gyorsítótár: ${gen.cache.length} / ${model.cfg.block_size}, újraépítve ${gen.rebuilds}×`;
      await new Promise((r) => setTimeout(r, 0)); // a böngésző itt rajzol és kezeli a kattintásokat
    }
  } finally {
    running = false;
    ui.start.disabled = false;
    ui.stop.disabled = true;
    render();
  }
}

ui.start.addEventListener("click", () => generate().catch(showError));
ui.stop.addEventListener("click", () => (running = false));

// Visszanézés: generálás után az egér alatti token lépése; az egér elhagyásakor vissza a legutolsóra.
ui.output.addEventListener("mouseover", (e) => {
  if (running || !attention) return;
  const el = (e.target as HTMLElement).closest<HTMLElement>("[data-step]");
  const step = el ? Number(el.dataset.step) : null;
  if (step === null || step === viewStep) return;
  viewStep = step;
  attention.draw(step);
  render();
});
ui.output.addEventListener("mouseleave", () => {
  if (viewStep === null || !attention) return;
  viewStep = null;
  attention.draw(attention.steps.length - 1);
  render();
});
ui.prompt.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) generate().catch(showError);
});

init().catch(showError);
