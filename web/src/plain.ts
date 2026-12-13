// „Folyó szöveg” mód (mint a Python --plain): a B formájú szövegből elhagyja a versszámokat és a
// fejezetcímeket. Csak a megjelenítést érinti, a modell ugyanúgy generálja őket.
const HEADER = /^.+ \d+\. rész$/; // pl. „Mózes első könyve 1. rész”
const VERSE = /^\d+ (.*)$/; // pl. „1 Kezdetben teremté Isten …”

export function plainText(text: string): string {
  let out = "";
  let started = false;
  for (const line of text.split("\n")) {
    if (!line) continue;
    if (HEADER.test(line)) {
      if (started) out += "\n\n"; // fejezetcím → bekezdéshatár
      started = false;
      continue;
    }
    const m = VERSE.exec(line);
    out += (started ? " " : "") + (m ? m[1] : line); // a versek szóközzel egymás után
    started = true;
  }
  return out;
}
