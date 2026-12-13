// Mintavétel: a logitokból valószínűségek, majd egy véletlen húzás – ugyanaz, mint a Python sampling_probs.
// Sorrend: temperature → top-k → top-p.

/** A húzáshoz használt valószínűségek.
 *  temperature: 1 = a modell saját eloszlása, < 1 élesebb, > 1 laposabb, 0 = mindig a legvalószínűbb;
 *  topK: csak a k legvalószínűbb token maradhat (0 vagy ≥ V: kikapcsolva);
 *  topP: csak a legvalószínűbbek maradnak, amíg együttes valószínűségük el nem éri p-t (1: kikapcsolva). */
export function samplingProbs(logits: Float32Array, temperature = 1, topK = 0, topP = 1): Float64Array {
  const V = logits.length;
  const probs = new Float64Array(V);
  if (temperature < 0) throw new Error("a temperature nem lehet negatív");
  if (temperature === 0) {
    let best = 0;
    for (let i = 1; i < V; i++) if (logits[i] > logits[best]) best = i;
    probs[best] = 1;
    return probs;
  }
  for (let i = 0; i < V; i++) probs[i] = logits[i] / temperature;

  if (topK > 0 && topK < V) {
    const kth = [...probs].sort((a, b) => b - a)[topK - 1]; // a k-adik legnagyobb logit
    for (let i = 0; i < V; i++) if (probs[i] < kth) probs[i] = -Infinity;
  }
  // Softmax (a legnagyobb levonásával, hogy az exp ne csorduljon túl).
  let max = -Infinity;
  for (let i = 0; i < V; i++) if (probs[i] > max) max = probs[i];
  let sum = 0;
  for (let i = 0; i < V; i++) {
    probs[i] = Math.exp(probs[i] - max);
    sum += probs[i];
  }
  for (let i = 0; i < V; i++) probs[i] /= sum;

  if (topP < 1) {
    // Egy token kiesik, ha az előtte lévők (valószínűség szerint csökkenő sorrendben) már együtt elérték
    // a p-t. A legvalószínűbb token így mindig bent marad.
    const order = [...probs.keys()].sort((a, b) => probs[b] - probs[a]);
    let before = 0;
    let kept = 0;
    for (const i of order) {
      const p = probs[i];
      if (before >= topP) probs[i] = 0;
      else kept += p;
      before += p;
    }
    for (let i = 0; i < V; i++) probs[i] /= kept;
  }
  return probs;
}

/** Egy húzás az eloszlásból: a [0, 1) véletlen számot a halmozott valószínűségek közt keressük meg. */
export function sample(probs: Float64Array, random: () => number): number {
  const r = random();
  let acc = 0;
  for (let i = 0; i < probs.length; i++) {
    acc += probs[i];
    if (r < acc) return i;
  }
  for (let i = probs.length - 1; i >= 0; i--) if (probs[i] > 0) return i; // kerekítési maradék
  return 0;
}

/** Egyszerű, seedelhető véletlenszám-generátor (mulberry32): ugyanaz a seed ugyanazt a sorozatot adja.
 *  A Math.random nem seedelhető, a PyTorch-éval pedig úgysem egyezne a sorozat. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A legvalószínűbb n jelölt (a „Mit lát a modell?” panelhez). */
export function topCandidates(probs: Float64Array, n: number): { id: number; p: number }[] {
  return [...probs.keys()]
    .sort((a, b) => probs[b] - probs[a])
    .slice(0, n)
    .map((id) => ({ id, p: probs[id] }));
}
