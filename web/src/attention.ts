// Az élő figyelemtérkép: tokenenként eltárolja mind a 36 fej (6 réteg × 6 fej) figyelemsúlyait, kirajzolja
// a fejrácsot, és megmondja, hogy a kiválasztott fej (vagy egy réteg átlaga) mennyi súlyt ad egy-egy
// korábbi tokenre – ebből színezi a felület a szöveget.

import type { GPTConfig } from "./model.ts";

/** Egy generálási lépés figyelme: az új token kiszámításakor a kontextus minden pozíciójára jutó súly. */
export interface AttentionStep {
  start: number; // a kontextus első tokenjének indexe a teljes tokensorban
  length: number; // a kontextus hossza (pozíciók)
  weights: Float32Array; // [n_layer × n_head × length]
}

/** A kiválasztás: egy fej, vagy (head === null) egy réteg összes fejének átlaga. */
export interface Selection {
  layer: number;
  head: number | null;
}

const STRIP = 48; // a csík ennyi legutóbbi pozíciót mutat
const PX = 2; // ennyi CSS-pixel egy pozíció a csíkon

/** A szín erőssége a súlyból: négyzetgyök, hogy a kis súlyok is látsszanak (0 → 0, 0,25 → 0,5, 1 → 1). */
export const intensity = (w: number) => Math.sqrt(Math.max(0, Math.min(1, w)));

export class AttentionView {
  steps: AttentionStep[] = [];
  selection: Selection = { layer: 0, head: 0 };
  private cfg: GPTConfig;
  private sumDistance: Float64Array; // fejenként a figyelési távolságok összege, a lépéseken át
  private cells: { canvas: HTMLCanvasElement; caption: HTMLElement; box: HTMLElement }[] = [];
  private rowLabels: HTMLElement[] = [];
  private shownStep = -1;
  private grid: HTMLElement;
  private tokenAt: (index: number) => string;
  private onSelect: () => void;

  constructor(grid: HTMLElement, tokenAt: (index: number) => string, onSelect: () => void, cfg: GPTConfig) {
    this.grid = grid;
    this.tokenAt = tokenAt;
    this.onSelect = onSelect;
    this.cfg = cfg;
    this.sumDistance = new Float64Array(cfg.n_layer * cfg.n_head);
    this.build();
    this.draw(-1);
    // A csíkok a színséma színeivel rajzolódnak: világos/sötét váltáskor újra kell rajzolni őket.
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.draw(this.shownStep));
  }

  reset(cfg: GPTConfig): void {
    const rebuild = cfg.n_layer !== this.cfg.n_layer || cfg.n_head !== this.cfg.n_head;
    this.cfg = cfg;
    this.steps = [];
    this.sumDistance = new Float64Array(cfg.n_layer * cfg.n_head);
    this.shownStep = -1;
    if (rebuild) {
      this.selection = { layer: 0, head: 0 };
      this.build();
    }
    this.draw(-1);
  }

  /** Egy lépés eltárolása a modell record tömbjéből ([n_layer × n_head × block_size], lásd model.ts). */
  add(record: Float32Array, start: number, length: number): void {
    const { n_layer, n_head, block_size } = this.cfg;
    const weights = new Float32Array(n_layer * n_head * length);
    for (let lh = 0; lh < n_layer * n_head; lh++) {
      weights.set(record.subarray(lh * block_size, lh * block_size + length), lh * length);
      // Átlagos távolság: a súlyokkal súlyozva hány pozícióval néz vissza (0 = önmagára).
      let d = 0;
      for (let s = 0; s < length; s++) d += weights[lh * length + s] * (length - 1 - s);
      this.sumDistance[lh] += d;
    }
    this.steps.push({ start, length, weights });
  }

  /** A kiválasztott fej (vagy rétegátlag) súlya a step. lépésben a kontextus s. pozícióján. */
  weight(step: AttentionStep, s: number, sel: Selection = this.selection): number {
    const { n_head } = this.cfg;
    if (sel.head !== null) return step.weights[(sel.layer * n_head + sel.head) * step.length + s];
    let w = 0;
    for (let h = 0; h < n_head; h++) w += step.weights[(sel.layer * n_head + h) * step.length + s];
    return w / n_head;
  }

  selectionName(sel: Selection = this.selection): string {
    return sel.head === null ? `${sel.layer + 1}. réteg átlaga` : `${sel.layer + 1}. réteg, ${sel.head + 1}. fej`;
  }

  /** A rács újrarajzolása a megadott lépés súlyaival (-1: üres rács). */
  draw(stepIndex: number): void {
    this.shownStep = stepIndex;
    const step = this.steps[stepIndex];
    const { n_layer, n_head } = this.cfg;
    const style = getComputedStyle(this.grid);
    const rgb = style.getPropertyValue("--attn-rgb").trim() || "138 90 28";
    const bg = style.getPropertyValue("--bg").trim() || "#fbfaf7";
    const n = this.steps.length;
    for (let l = 0; l < n_layer; l++) {
      for (let h = 0; h < n_head; h++) {
        const lh = l * n_head + h;
        const { canvas, caption, box } = this.cells[lh];
        const ctx = canvas.getContext("2d")!;
        ctx.setTransform(canvas.width / (STRIP * PX), 0, 0, canvas.height / 14, 0, 0);
        ctx.fillStyle = bg;
        ctx.fillRect(0, 0, STRIP * PX, 14);
        if (step) {
          const first = Math.max(0, step.length - STRIP);
          for (let s = first; s < step.length; s++) {
            const a = intensity(step.weights[lh * step.length + s]);
            if (a < 0.02) continue;
            ctx.fillStyle = `rgb(${rgb} / ${a})`;
            ctx.fillRect((STRIP - (step.length - s)) * PX, 0, PX, 14);
          }
        }
        caption.textContent = n ? `↶ ${fmt(this.sumDistance[lh] / n, 1)}` : "";
        box.classList.toggle("selected", this.selection.head === h && this.selection.layer === l);
        box.title = this.describe(l, h, step);
      }
      this.rowLabels[l].classList.toggle("selected", this.selection.head === null && this.selection.layer === l);
    }
  }

  private describe(l: number, h: number, step: AttentionStep | undefined): string {
    const lh = l * this.cfg.n_head + h;
    const lines = [`${l + 1}. réteg, ${h + 1}. fej`];
    if (this.steps.length) {
      lines.push(`átlagosan ${fmt(this.sumDistance[lh] / this.steps.length, 1)} pozícióval néz vissza ` +
        `(${this.steps.length} lépés átlaga)`);
    }
    if (step) {
      let best = 0;
      for (let s = 1; s < step.length; s++) {
        if (step.weights[lh * step.length + s] > step.weights[lh * step.length + best]) best = s;
      }
      const w = step.weights[lh * step.length + best];
      lines.push(`most a legerősebb: „${visible(this.tokenAt(step.start + best))}” ` +
        `(${step.length - 1 - best} pozícióval vissza), súly ${fmt(w, 2)}`);
    }
    lines.push("Kattints rá, hogy a szövegben is lásd.");
    return lines.join("\n");
  }

  private build(): void {
    const { n_layer, n_head } = this.cfg;
    this.grid.replaceChildren();
    this.cells = [];
    this.rowLabels = [];
    this.grid.style.gridTemplateColumns = `auto repeat(${n_head}, minmax(0, ${STRIP * PX + 8}px))`;
    this.grid.append(document.createElement("span"));
    for (let h = 0; h < n_head; h++) {
      const th = document.createElement("span");
      th.className = "attn-col";
      th.textContent = `${h + 1}. fej`;
      this.grid.append(th);
    }
    for (let l = 0; l < n_layer; l++) {
      const label = document.createElement("button");
      label.type = "button";
      label.className = "attn-row";
      label.textContent = `${l + 1}. réteg`;
      label.title = `A ${l + 1}. réteg ${n_head} fejének átlaga a szövegben`;
      label.addEventListener("click", () => this.select({ layer: l, head: null }));
      this.rowLabels.push(label);
      this.grid.append(label);
      for (let h = 0; h < n_head; h++) {
        const box = document.createElement("button");
        box.type = "button";
        box.className = "attn-cell";
        box.setAttribute("aria-label", `${l + 1}. réteg, ${h + 1}. fej`);
        const canvas = document.createElement("canvas");
        const dpr = window.devicePixelRatio || 1;
        canvas.width = STRIP * PX * dpr;
        canvas.height = 14 * dpr;
        canvas.style.width = `${STRIP * PX}px`;
        canvas.style.height = "14px";
        // Egérrel a csík fölött: melyik pozíció, melyik token, mekkora súly.
        canvas.addEventListener("mousemove", (e) => {
          const step = this.steps[this.shownStep];
          if (!step) return;
          const back = STRIP - Math.floor(e.offsetX / PX); // 1 = a legutolsó pozíció
          const s = step.length - back;
          if (s < 0) return;
          const w = step.weights[(l * n_head + h) * step.length + s];
          canvas.title = `${back - 1} pozícióval vissza: „${visible(this.tokenAt(step.start + s))}”, súly ${fmt(w, 3)}`;
        });
        const caption = document.createElement("span");
        caption.className = "attn-caption";
        box.append(canvas, caption);
        box.addEventListener("click", () => this.select({ layer: l, head: h }));
        this.cells.push({ canvas, caption, box });
        this.grid.append(box);
      }
    }
  }

  private select(sel: Selection): void {
    this.selection = sel;
    this.draw(this.shownStep);
    this.onSelect();
  }
}

const fmt = (x: number, digits: number) =>
  x.toLocaleString("hu-HU", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const visible = (s: string) => s.replaceAll(" ", "␣").replaceAll("\n", "↵");
