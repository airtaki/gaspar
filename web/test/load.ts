// Segéd a tesztekhez: egy exportált modell beolvasása a lemezről (a böngészőben ugyanez fetch-csel megy).
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { GPT, type Manifest } from "../src/model.ts";
import { tokenizerFromData } from "../src/tokenizer.ts";

export const ROOT = join(import.meta.dirname, "..", "..");
const MODELS = join(ROOT, "web", "public", "models");

export function exportedModels(): string[] {
  return existsSync(MODELS) ? readdirSync(MODELS).filter((d) => existsSync(join(MODELS, d, "manifest.json"))) : [];
}

/** Egy fájl bájtjai önálló ArrayBuffer-ként (a Node Buffer egy nagyobb, közös tárba is mutathat). */
export function readArrayBuffer(path: string): ArrayBuffer {
  const buf = readFileSync(path);
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) as ArrayBuffer;
}

export function loadExported(name: string) {
  const dir = join(MODELS, name);
  const manifest: Manifest = JSON.parse(readFileSync(join(dir, "manifest.json"), "utf8"));
  const model = new GPT(manifest, readArrayBuffer(join(dir, "weights.bin")));
  const tok = tokenizerFromData(manifest.tokenizer);
  const test = JSON.parse(readFileSync(join(dir, "test.json"), "utf8"));
  const logits = new Float32Array(readArrayBuffer(join(dir, "test_logits.bin")));
  const attention = new Float32Array(readArrayBuffer(join(dir, "test_attention.bin")));
  return { manifest, model, tok, test, logits, attention };
}
