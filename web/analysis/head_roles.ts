// A figyelőfejek szerepének mérése a validációs szöveg elején (teacher forcing): minden lépésben rögzítjük
// mind a 36 fej figyelmét, és megnézzük, mennyi súlyt adnak bizonyos pozíciókra. Futtatás: npm run heads
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { Generator } from "../src/generate.ts";
import { loadExported, ROOT } from "../test/load.ts";

const { model, tok, test } = loadExported(process.argv[2] ?? "steps10k");
const text = readFileSync(join(ROOT, test.val_text), "utf8").slice(0, 6000);
const ids = tok.encode(text);
const { n_layer: L, n_head: H, block_size: B } = model.cfg;
const record = new Float32Array(L * H * B);
const gen = new Generator(model, ids.slice(0, 1));
const acc = { prev1: new Float64Array(L * H), self: new Float64Array(L * H), verse: new Float64Array(L * H),
  word: new Float64Array(L * H), dist: new Float64Array(L * H) };
const n = { all: 0, verse: 0, word: 0 };
const isLetter = (c: string) => /\p{L}/u.test(c);
for (let i = 0; i < ids.length - 1; i++) {
  gen.nextLogits(record);
  const start = gen.contextStart, len = gen.cache.length; // query = ids[i] at position len-1
  const q = i, tgt = i + 1;
  const w = (lh: number, idx: number) => (idx >= start && idx <= q ? record[lh * B + (idx - start)] : 0);
  n.all++;
  // versszám: a kérdező „\n”, a következő karakter számjegy; az előző vers számjegyei
  let verseIdx: number[] = [];
  if (text[q] === "\n" && /\d/.test(text[tgt])) {
    let p = q - 1;
    while (p >= 0 && text[p] !== "\n") p--;
    for (let k = p + 1; k <= q && /\d/.test(text[k]); k++) verseIdx.push(k);
    if (verseIdx.length) n.verse++;
  }
  // szó belseje: a kérdező legalább a szó 3. betűje; a szó első betűje
  let space = -1;
  if (isLetter(text[q]) && q > 0 && isLetter(text[q - 1])) {
    let p = q;
    while (p > 0 && isLetter(text[p - 1])) p--;
    if (p > 0 && text[p - 1] === " " && q - p >= 2) { space = p - 1; n.word++; }
  }
  for (let lh = 0; lh < L * H; lh++) {
    acc.prev1[lh] += w(lh, q - 1);
    acc.self[lh] += w(lh, q);
    let d = 0;
    for (let s = 0; s < len; s++) d += record[lh * B + s] * (len - 1 - s);
    acc.dist[lh] += d;
    for (const k of verseIdx) acc.verse[lh] += w(lh, k);
    if (space >= 0) acc.word[lh] += w(lh, space + 1);
  }
  gen.push(ids[i + 1]);
}
const name = (lh: number) => `${Math.floor(lh / H) + 1}.r ${lh % H + 1}.f`;
const top = (arr: Float64Array, cnt: number, label: string) => {
  const order = [...arr.keys()].sort((a, b) => arr[b] - arr[a]).slice(0, 5);
  console.log(label, `(${cnt} eset):`, order.map((lh) => `${name(lh)} ${(arr[lh] / cnt).toFixed(2)}`).join(" | "));
  const avg = arr.reduce((a, b) => a + b, 0) / arr.length / cnt;
  console.log("   36 fej átlaga:", avg.toFixed(3));
};
console.log(`${ids.length} karakter`);
top(acc.prev1, n.all, "előző karakter");
top(acc.self, n.all, "önmaga");
top(acc.verse, n.verse, "előző versszám (sortörés után)");
top(acc.word, n.word, "a szó első betűje (szó belsejében, ≥3. betű)");
console.log("átl. távolság rétegenként:", [...Array(L).keys()].map((l) => {
  let s = 0; for (let h = 0; h < H; h++) s += acc.dist[l * H + h]; return (s / H / n.all).toFixed(1);
}).join(" · "));
