// A TypeScript-tokenizáló összevetése a Pythonéval a modell teljes validációs szövegén:
// a kódolásnak tokenre azonosnak kell lennie a Python által írt val.bin-nel, a dekódolásnak az eredetivel.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { ROOT, exportedModels, loadExported, readArrayBuffer } from "./load.ts";

for (const name of exportedModels()) {
  test(`${name}: a tokenizálás egyezik a Pythonéval a teljes validációs szövegen`, () => {
    const { tok, test: t } = loadExported(name);
    const text = readFileSync(join(ROOT, t.val_text), "utf8");
    const bytes = readArrayBuffer(join(ROOT, t.val_bin));
    const expected = Array.from(t.val_dtype === "uint16" ? new Uint16Array(bytes) : new Uint8Array(bytes));
    const start = performance.now();
    const ids = tok.encode(text);
    const ms = performance.now() - start;
    console.log(`  ${name}: ${text.length.toLocaleString()} karakter → ${ids.length.toLocaleString()} token, ${ms.toFixed(0)} ms`);
    assert.equal(ids.length, expected.length);
    const first = ids.findIndex((id, i) => id !== expected[i]);
    assert.equal(first, -1, `az első eltérés a ${first}. tokennél`);
    assert.equal(tok.decode(ids), text);
  });
}
