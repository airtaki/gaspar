// A KV-cache és a mintavétel ellenőrzése.
import assert from "node:assert/strict";
import { test } from "node:test";
import { Generator } from "../src/generate.ts";
import { argmax } from "../src/model.ts";
import { mulberry32, sample, samplingProbs } from "../src/sampling.ts";
import { exportedModels, loadExported } from "./load.ts";

for (const name of exportedModels()) {
  test(`${name}: KV-cache-sel lépésenként ugyanazok a logitok, mint elölről számolva`, () => {
    const { model, test: t } = loadExported(name);
    const ids: number[] = [...t.greedy.prompt_ids];
    const gen = new Generator(model, ids);
    let maxDiff = 0;
    for (let step = 0; step < 20; step++) {
      const cached = gen.nextLogits();
      const full = model.forward(gen.ids);
      for (let i = 0; i < full.length; i++) maxDiff = Math.max(maxDiff, Math.abs(cached[i] - full[i]));
      gen.push(argmax(cached));
    }
    console.log(`  ${name}: 20 lépés, legnagyobb eltérés ${maxDiff.toExponential(2)}`);
    assert.ok(maxDiff < 1e-4);
  });

  test(`${name}: mohó generálás KV-cache-sel = a PyTorch mohó szövege`, () => {
    const { model, tok, test: t } = loadExported(name);
    const gen = new Generator(model, t.greedy.prompt_ids);
    const start = performance.now();
    for (let i = 0; i < t.greedy.output_ids.length; i++) gen.push(argmax(gen.nextLogits()));
    const s = (performance.now() - start) / 1000;
    console.log(`  ${name}: ${t.greedy.output_ids.length} token ${s.toFixed(2)} s alatt ` +
      `(${(t.greedy.output_ids.length / s).toFixed(0)} token/s KV-cache-sel)`);
    assert.equal(tok.decode(gen.ids), t.greedy.text);
  });

  test(`${name}: 600 token a 256-os ablakon túl (a gyorsítótár újraépítésével)`, () => {
    const { model, tok, test: t } = loadExported(name);
    const gen = new Generator(model, t.greedy.prompt_ids);
    const random = mulberry32(1);
    const start = performance.now();
    for (let i = 0; i < 600; i++) gen.push(sample(samplingProbs(gen.nextLogits(), 0.8), random));
    const s = (performance.now() - start) / 1000;
    console.log(`  ${name}: 600 token ${s.toFixed(1)} s alatt (${(600 / s).toFixed(0)} token/s), ` +
      `${gen.rebuilds} újraépítés; vége: ${JSON.stringify(tok.decode(gen.ids.slice(-30)))}`);
    assert.ok(gen.rebuilds >= 1);
    assert.equal(gen.cache.length <= model.cfg.block_size, true);
  });
}

test("mintavétel: T = 0, top-k, top-p, seed", () => {
  const logits = new Float32Array([2, 1, 0.5, 0, -1]);
  assert.deepEqual([...samplingProbs(logits, 0)], [1, 0, 0, 0, 0]);
  const p1 = samplingProbs(logits, 1);
  assert.ok(Math.abs(p1.reduce((a, b) => a + b, 0) - 1) < 1e-12);
  const k2 = samplingProbs(logits, 1, 2);
  assert.equal(k2.filter((p) => p > 0).length, 2);
  // top-p: a 2-es logit valószínűsége ~0,57; p = 0,5-nél csak ő marad, p = 0,6-nál ő és a második.
  assert.equal(samplingProbs(logits, 1, 0, 0.5).filter((p) => p > 0).length, 1);
  assert.equal(samplingProbs(logits, 1, 0, 0.6).filter((p) => p > 0).length, 2);
  // Ugyanaz a seed ugyanazt a húzássorozatot adja; a gyakoriságok a valószínűségeket közelítik.
  const draw = (seed: number) => { const r = mulberry32(seed); return Array.from({ length: 20 }, () => sample(p1, r)); };
  assert.deepEqual(draw(7), draw(7));
  const r = mulberry32(3);
  const counts = new Array(5).fill(0);
  for (let i = 0; i < 100000; i++) counts[sample(p1, r)]++;
  counts.forEach((c, i) => assert.ok(Math.abs(c / 100000 - p1[i]) < 0.01));
});
