// A GPT előre-számítása (forward) TypeScriptben – ugyanaz, mint a gaspar/model.py, lépésről lépésre:
//   tokenek → beágyazás + pozíció → n_layer × blokk → LayerNorm → kimeneti réteg → logitok
//   blokk:  x = x + figyelem(LN(x));  x = x + feed-forward(LN(x))
// A súlyokat a scripts/15_export_web.py írja ki (manifest.json + weights.bin).

import { addInPlace, geluInPlace, layerNorm, linear, reluInPlace, softmaxInPlace } from "./ops.ts";
import type { TokenizerData } from "./tokenizer.ts";

export interface GPTConfig {
  vocab_size: number;
  block_size: number;
  n_layer: number;
  n_head: number;
  n_embd: number;
  activation?: "relu" | "gelu";
  tie_weights?: boolean;
}

export interface TensorInfo {
  name: string;
  shape: number[];
  offset?: number; // floatokban számolva, a weights.bin elejétől
  length?: number;
  same_as?: string; // súlymegosztás: ugyanaz a tenzor, mint ez
}

export interface Manifest {
  name: string;
  config: GPTConfig;
  params: number;
  tokenizer: TokenizerData;
  dtype: "float32";
  tensors: TensorInfo[];
  step?: number;
  val_char?: number;
  val_sliding_char?: number;
}

export class GPT {
  readonly cfg: GPTConfig;
  private readonly w = new Map<string, Float32Array>();

  constructor(manifest: Manifest, weights: ArrayBuffer) {
    this.cfg = manifest.config;
    for (const t of manifest.tensors) {
      if (t.offset === undefined) continue;
      // Nem másolunk: a Float32Array csak egy „nézet” a letöltött bájtokra.
      this.w.set(t.name, new Float32Array(weights, t.offset * 4, t.length));
    }
    for (const t of manifest.tensors) {
      if (t.same_as) this.w.set(t.name, this.get(t.same_as));
    }
  }

  private get(name: string): Float32Array {
    const t = this.w.get(name);
    if (!t) throw new Error(`hiányzó súly: ${name}`);
    return t;
  }

  /** A logitok a bemenet minden pozíciójára ([T × V]), vagy – alapból – csak az utolsóra ([V]).
   *  A bemenetből legfeljebb az utolsó block_size tokent használja, mint a Python next_token_logits. */
  forward(ids: number[], allPositions = false): Float32Array {
    const { block_size, n_embd: C, n_layer, n_head, vocab_size: V } = this.cfg;
    const ctx = ids.slice(-block_size);
    const T = ctx.length;

    // 1. Token- és pozíció-beágyazás: két sor kikeresése és összeadása.
    const tokEmb = this.get("token_embedding_table.weight");
    const posEmb = this.get("position_embedding_table.weight");
    const x = new Float32Array(T * C);
    for (let t = 0; t < T; t++) {
      const id = ctx[t];
      if (id < 0 || id >= V) throw new Error(`érvénytelen token: ${id}`);
      for (let i = 0; i < C; i++) x[t * C + i] = tokEmb[id * C + i] + posEmb[t * C + i];
    }

    // 2. A blokkok.
    for (let l = 0; l < n_layer; l++) {
      const p = `blocks.${l}.`;
      const h1 = layerNorm(x, T, C, this.get(p + "ln1.weight"), this.get(p + "ln1.bias"));
      addInPlace(x, this.attention(h1, T, p));
      const h2 = layerNorm(x, T, C, this.get(p + "ln2.weight"), this.get(p + "ln2.bias"));
      addInPlace(x, this.feedForward(h2, T, p));
    }

    // 3. Záró LayerNorm és kimeneti réteg – ha csak a következő token kell, elég az utolsó sorra.
    const rows = allPositions ? x : x.subarray((T - 1) * C);
    const n = allPositions ? T : 1;
    const h = layerNorm(rows, n, C, this.get("ln_f.weight"), this.get("ln_f.bias"));
    return linear(h, n, C, this.get("lm_head.weight"), V, this.get("lm_head.bias"));
  }

  /** Többfejes, oksági (csak a múltra figyelő) önfigyelem. */
  private attention(h: Float32Array, T: number, p: string): Float32Array {
    const { n_embd: C, n_head } = this.cfg;
    const hs = C / n_head;
    const scale = 1 / Math.sqrt(hs);
    // Egyetlen mátrixszorzás adja mindhárom vektort: egy sor = [q (C) | k (C) | v (C)],
    // és ezeken belül a h. fej a h·hs … (h+1)·hs oszlopokban van.
    const qkv = linear(h, T, C, this.get(p + "attn.qkv.weight"), 3 * C);
    const y = new Float32Array(T * C);
    const scores = new Float64Array(T);
    for (let head = 0; head < n_head; head++) {
      const qo = head * hs;
      const ko = C + head * hs;
      const vo = 2 * C + head * hs;
      for (let t = 0; t < T; t++) {
        // Pontszám a t. pozíció kérdése és az s ≤ t pozíciók kulcsa között; a jövő (s > t) kimarad.
        for (let s = 0; s <= t; s++) {
          let dot = 0;
          for (let i = 0; i < hs; i++) dot += qkv[t * 3 * C + qo + i] * qkv[s * 3 * C + ko + i];
          scores[s] = dot * scale;
        }
        softmaxInPlace(scores, 0, t + 1);
        // A kimenet az értékvektorok súlyozott átlaga.
        for (let i = 0; i < hs; i++) {
          let acc = 0;
          for (let s = 0; s <= t; s++) acc += scores[s] * qkv[s * 3 * C + vo + i];
          y[t * C + head * hs + i] = acc;
        }
      }
    }
    return linear(y, T, C, this.get(p + "attn.proj.weight"), C, this.get(p + "attn.proj.bias"));
  }

  /** Feed-forward: C → 4C → aktiváció → C. */
  private feedForward(h: Float32Array, T: number, p: string): Float32Array {
    const C = this.cfg.n_embd;
    const a = linear(h, T, C, this.get(p + "ffwd.net.0.weight"), 4 * C, this.get(p + "ffwd.net.0.bias"));
    if (this.cfg.activation === "gelu") geluInPlace(a);
    else reluInPlace(a);
    return linear(a, T, 4 * C, this.get(p + "ffwd.net.2.weight"), C, this.get(p + "ffwd.net.2.bias"));
  }
}

/** A legvalószínűbb token indexe (mohó dekódolás, T = 0). Holtversenynél az első, mint a torch.argmax. */
export function argmax(a: Float32Array): number {
  let best = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[best]) best = i;
  return best;
}
