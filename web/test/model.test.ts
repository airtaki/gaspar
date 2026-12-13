// A TypeScript-modell összevetése a PyTorch-csal (a próbaadatokat a scripts/15_export_web.py írja).
//   1. ugyanarra a bemenetre ugyanazok a logitok (kerekítési eltéréssel);
//   2. mohó dekódolással (T = 0) ugyanaz a generált szöveg.
import assert from "node:assert/strict";
import { test } from "node:test";
import { argmax, KVCache } from "../src/model.ts";
import { exportedModels, loadExported } from "./load.ts";

for (const name of exportedModels()) {
  test(`${name}: a logitok egyeznek a PyTorch-éval`, () => {
    const { model, test: t, logits: expected } = loadExported(name);
    const [T, V] = t.logits_shape;
    const start = performance.now();
    const got = model.forward(t.input_ids, true);
    const ms = performance.now() - start;
    assert.equal(got.length, T * V);
    let maxDiff = 0;
    let maxAbs = 0;
    for (let i = 0; i < got.length; i++) {
      maxDiff = Math.max(maxDiff, Math.abs(got[i] - expected[i]));
      maxAbs = Math.max(maxAbs, Math.abs(expected[i]));
    }
    // Ugyanaz-e a legvalószínűbb token minden pozíción?
    let sameArgmax = 0;
    for (let r = 0; r < T; r++) {
      if (argmax(got.subarray(r * V, (r + 1) * V)) === argmax(expected.subarray(r * V, (r + 1) * V))) sameArgmax++;
    }
    console.log(`  ${name}: ${T} token, ${ms.toFixed(0)} ms; legnagyobb eltérés ${maxDiff.toExponential(2)} ` +
      `(a logitok nagysága ≤ ${maxAbs.toFixed(1)}); azonos legvalószínűbb token: ${sameArgmax}/${T}`);
    assert.ok(maxDiff < 1e-3, `túl nagy eltérés: ${maxDiff}`);
    assert.equal(sameArgmax, T);
  });

  test(`${name}: a mohó generálás ugyanazt a szöveget adja`, () => {
    const { model, tok, test: t } = loadExported(name);
    const ids: number[] = [...t.greedy.prompt_ids];
    const start = performance.now();
    for (let i = 0; i < t.greedy.output_ids.length; i++) ids.push(argmax(model.forward(ids)));
    const ms = performance.now() - start;
    const out = ids.slice(t.greedy.prompt_ids.length);
    const text = tok.decode(ids);
    console.log(`  ${name}: ${out.length} token ${(ms / 1000).toFixed(1)} s alatt ` +
      `(${(out.length / (ms / 1000)).toFixed(1)} token/s, KV-cache nélkül): ${JSON.stringify(text)}`);
    assert.deepEqual(out, t.greedy.output_ids);
    assert.equal(text, t.greedy.text);
  });
}

for (const name of exportedModels()) {
  test(`${name}: a figyelemsúlyok egyeznek a PyTorch-éval (utolsó pozíció, minden fej)`, () => {
    const { model, test: t, attention } = loadExported(name);
    const [L, H, T] = t.attention_shape;
    const block = model.cfg.block_size;
    const record = new Float32Array(L * H * block);
    model.forwardCached(t.input_ids, new KVCache(model.cfg), false, record);
    let maxDiff = 0;
    let maxRowSumErr = 0;
    for (let lh = 0; lh < L * H; lh++) {
      let sum = 0;
      for (let s = 0; s < T; s++) {
        maxDiff = Math.max(maxDiff, Math.abs(record[lh * block + s] - attention[lh * T + s]));
        sum += record[lh * block + s];
      }
      maxRowSumErr = Math.max(maxRowSumErr, Math.abs(sum - 1));
    }
    console.log(`  ${name}: ${L}×${H} fej × ${T} pozíció; legnagyobb eltérés ${maxDiff.toExponential(2)}, ` +
      `sorösszeg-hiba ${maxRowSumErr.toExponential(2)}`);
    assert.ok(maxDiff < 1e-4);
    assert.ok(maxRowSumErr < 1e-5);
  });
}
