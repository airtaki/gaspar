// Tokenenkénti generálás KV-cache-sel.
//
// A gyorsítótárba legfeljebb block_size (256) pozíció fér. Ha a szöveg ennél hosszabb lesz, az ablaknak
// tovább kell csúsznia – de a pozíció-beágyazás miatt ekkor MINDEN token pozíciója eggyel eltolódik, és a
// tárolt K, V vektorok érvényüket vesztik. Két lehetőség van:
//   - minden új tokennél elölről számolni az utolsó 256 tokent (ezt csinálja a Python; pontos, de lassú);
//   - ha betelt az ablak, csak az utolsó 128 tokent tartjuk meg, azokra egyszer újraépítjük a gyorsítótárat,
//     és onnan ismét tokenenként haladunk.
// Itt a másodikat választjuk: a modell így mindig 128–256 tokennyi előzményt lát (a Python mindig 256-ot),
// cserébe 128 tokenenként csak egyszer kell újraszámolni. A 7. fázis mérése szerint 128 karakter után a
// további előzmény már alig javít (0,99 → 0,98), így a minőségi különbség kicsi.

import { GPT, KVCache } from "./model.ts";

export class Generator {
  readonly model: GPT;
  readonly ids: number[];
  readonly cache: KVCache;
  rebuilds = 0; // hányszor kellett újraépíteni a gyorsítótárat
  private windowStart: number;

  constructor(model: GPT, promptIds: number[]) {
    this.model = model;
    if (promptIds.length === 0) throw new Error("üres kezdőszöveg");
    this.ids = [...promptIds];
    this.cache = new KVCache(model.cfg);
    this.windowStart = Math.max(0, this.ids.length - model.cfg.block_size);
  }

  /** A következő token logitjai: a még nem feldolgozott tokeneket átvezeti a hálón (gyorsítótárral). */
  nextLogits(record?: Float32Array): Float32Array {
    const block = this.model.cfg.block_size;
    if (this.ids.length - this.windowStart > block) {
      this.windowStart = this.ids.length - Math.floor(block / 2);
      this.cache.reset();
      this.rebuilds++;
    }
    const pending = this.ids.slice(this.windowStart + this.cache.length);
    return this.model.forwardCached(pending, this.cache, false, record);
  }

  /** Az ablak első tokenjének indexe az ids-ben: a figyelemsúlyok s. eleme az ids[windowStart + s] tokené. */
  get contextStart(): number {
    return this.windowStart;
  }

  push(id: number): void {
    this.ids.push(id);
  }
}
