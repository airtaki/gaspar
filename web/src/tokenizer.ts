// A karakterszintű és a BPE-tokenizáló TypeScriptben – ugyanaz, mint a gaspar/tokenizer.py.
// Mindkettőnél a dekódolás a tokenek szövegének összefűzése; a kódolás a Pythonéval betűre azonos
// tokensorozatot kell adjon (a web/test/tokenizer.test.ts a teljes validációs szövegen ellenőrzi).

export interface TokenizerData {
  type: string;
  vocab_size: number;
  chars?: string[];
  merges?: [number, number][];
  tokens?: string[];
}

export interface Tokenizer {
  readonly type: string;
  readonly tokens: string[];
  encode(text: string): number[];
  decode(ids: number[]): string;
}

// Előzetes darabolás, mint a Pythonban (CHUNK_RE): szó a szó előtti szóközzel, számjegysor, egyéb karakter.
// A Python [^\W\d_] („betű”) megfelelője itt a \p{L}.
const CHUNK_RE = / ?\p{L}+|\p{Nd}+|[\s\S]/gu;

export class CharTokenizer implements Tokenizer {
  readonly type = "char";
  readonly tokens: string[];
  private readonly index: Map<string, number>;

  constructor(chars: string[]) {
    this.tokens = chars;
    this.index = new Map(chars.map((ch, i) => [ch, i]));
  }

  encode(text: string): number[] {
    const ids: number[] = [];
    for (const ch of text) { // for…of karakterenként (Unicode kódpontonként) halad, mint a Python
      const id = this.index.get(ch);
      if (id === undefined) throw new Error(`a szótárban nem szereplő karakter: ${JSON.stringify(ch)}`);
      ids.push(id);
    }
    return ids;
  }

  decode(ids: number[]): string {
    return ids.map((i) => this.tokens[i]).join("");
  }
}

export class BPETokenizer implements Tokenizer {
  readonly type = "bpe";
  readonly tokens: string[];
  private readonly base: number;
  private readonly charIndex: Map<string, number>;
  private readonly ranks = new Map<string, number>(); // "a,b" → az összevonás rangja
  private readonly cache = new Map<string, number[]>();

  constructor(chars: string[], merges: [number, number][]) {
    this.tokens = [...chars];
    for (const [a, b] of merges) this.tokens.push(this.tokens[a] + this.tokens[b]);
    this.base = chars.length;
    this.charIndex = new Map(chars.map((ch, i) => [ch, i]));
    merges.forEach(([a, b], rank) => this.ranks.set(`${a},${b}`, rank));
  }

  /** Egy szódarab: mindig a legkisebb rangú (legkorábban tanult) párt vonjuk össze, amíg van ilyen. */
  private mergeChunk(chunk: string): number[] {
    let ids: number[] = [];
    for (const ch of chunk) {
      const id = this.charIndex.get(ch);
      if (id === undefined) throw new Error(`a szótárban nem szereplő karakter: ${JSON.stringify(ch)}`);
      ids.push(id);
    }
    while (ids.length > 1) {
      let best = Infinity;
      for (let i = 0; i + 1 < ids.length; i++) {
        const r = this.ranks.get(`${ids[i]},${ids[i + 1]}`);
        if (r !== undefined && r < best) best = r;
      }
      if (best === Infinity) break;
      const merged: number[] = [];
      for (let i = 0; i < ids.length; i++) {
        if (i + 1 < ids.length && this.ranks.get(`${ids[i]},${ids[i + 1]}`) === best) {
          merged.push(this.base + best);
          i++; // a pár második tagját átugorjuk
        } else {
          merged.push(ids[i]);
        }
      }
      ids = merged;
    }
    return ids;
  }

  encode(text: string): number[] {
    const out: number[] = [];
    for (const [chunk] of text.matchAll(CHUNK_RE)) {
      let ids = this.cache.get(chunk);
      if (!ids) {
        ids = this.mergeChunk(chunk);
        this.cache.set(chunk, ids);
      }
      for (const id of ids) out.push(id);
    }
    return out;
  }

  decode(ids: number[]): string {
    return ids.map((i) => this.tokens[i]).join("");
  }
}

export function tokenizerFromData(data: TokenizerData): Tokenizer {
  if (data.type === "char" && data.chars) return new CharTokenizer(data.chars);
  if (data.type === "bpe" && data.chars && data.merges) return new BPETokenizer(data.chars, data.merges);
  throw new Error(`ezt a tokenizálót a böngészős változat nem ismeri: ${data.type}`);
}
