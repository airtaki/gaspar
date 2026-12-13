"""6. fázis: szöveg generálása egy tanított modellel.

A modell minden lépésben egy valószínűség-eloszlást ad a következő karakterre;
ebből húzunk egyet, hozzáfűzzük a szöveghez, és kezdjük elölről. A húzás módját
három gomb szabályozza (részletesen: gaspar/model.py, sampling_probs):
  --temperature  élesíti (< 1) vagy lapítja (> 1) az eloszlást; 0 = mindig a legvalószínűbb
  --top-k        csak a k legvalószínűbb karakter maradhat
  --top-p        csak a legvalószínűbbek maradnak, amíg együtt el nem érik a p valószínűséget

Módok:
  alap         folyamatos kiírás, karakterenként
  --compare    ugyanaz a prompt és seed több temperature-rel, egymás alatt
  --explain N  az első N lépésben kiírja a legvalószínűbb jelölteket és a kihúzott karaktert
  --plain      folyó szövegként írja ki: a versszámokat és a fejezetcímeket elrejti (a modell ugyanúgy
               generálja őket, csak nem látszanak); versenként, nem karakterenként jelenik meg

A prompt a tanítószöveg formáját is követheti (fejezetcím, majd számozott versek), a \\n sortörést jelent:
  uv run scripts/10_generate.py --prompt 'János írása szerint való szent evangyéliom 3. rész\\n16 '
"""

import argparse
import math
import re
import sys

import torch
import torch.nn.functional as F

from gaspar.checkpoint import load_model
from gaspar.data import pick_device
from gaspar.model import sampling_probs


def show(ch: str) -> str:
    """A láthatatlan karakterek jelölése a táblázatokban (többkarakteres tokenben is, pl. „␣az”)."""
    return ch.replace("\n", "↵").replace(" ", "␣")


def encode_prompt(tok, prompt: str, device: str) -> torch.Tensor:
    unknown = sorted({ch for ch in prompt if ch not in tok.stoi})
    if unknown:
        raise SystemExit(
            f"A promptban a modell számára ismeretlen karakter van: {' '.join(map(repr, unknown))}\n"
            "(A szótár csak a tanítószöveg karaktereit ismeri; pl. a w, a q és a nagy X nincs benne.)"
        )
    return torch.tensor([tok.encode(prompt)], device=device)


def sampling_label(args, temperature: float) -> str:
    parts = [f"T={temperature:g}"]
    if args.top_k is not None:
        parts.append(f"top-k={args.top_k}")
    if args.top_p is not None:
        parts.append(f"top-p={args.top_p:g}")
    return ", ".join(parts)


HEADER = re.compile(r"^.+ \d+\. rész$")  # pl. „Mózes első könyve 1. rész”
VERSE = re.compile(r"^\d+ (.*)$")  # pl. „1 Kezdetben teremté Isten …”


class PlainText:
    """Soronként átalakítja a B formájú szöveget folyó szöveggé (csak a kiírást, a modellt nem érinti).

    Fejezetcím → bekezdéshatár; „szám + szóköz” a sor elején → elhagyva; a versek szóközzel egymás után.
    """

    def __init__(self):
        self.line, self.started = "", False

    def feed(self, text: str) -> str:
        out = []
        for ch in text:
            if ch == "\n":
                out.append(self._line(self.line))
                self.line = ""
            else:
                self.line += ch
        return "".join(out)

    def flush(self) -> str:
        rest, self.line = self._line(self.line, last=True), ""
        return rest

    def _line(self, line: str, last: bool = False) -> str:
        if not line:
            return ""
        if HEADER.match(line):
            paragraph = "\n\n" if self.started else ""
            self.started = False
            return paragraph
        m = VERSE.match(line)
        text = m.group(1) if m else line
        sep = " " if self.started else ""
        self.started = True
        return sep + text


def stream(model, tok, idx, args, temperature: float, seed: int) -> None:
    """Generálás és kiírás karakterenként, ahogy megszületnek (--plain esetén versenként, számok nélkül)."""
    gen = torch.Generator().manual_seed(seed)
    plain = PlainText() if args.plain else None
    write = (lambda text: sys.stdout.write(plain.feed(text))) if plain else sys.stdout.write
    write(tok.decode(idx[0].tolist()))
    for idx_next in model.generate_stream(
        idx, args.max_new_tokens, temperature=temperature, top_k=args.top_k, top_p=args.top_p, generator=gen
    ):
        write(tok.decode(idx_next[0].tolist()))
        sys.stdout.flush()
    if plain:
        sys.stdout.write(plain.flush())
    print()


def explain(model, tok, idx, args) -> None:
    """Lépésenkénti magyarázat: mit javasol a modell, és mi lesz belőle a húzás után.

    Ugyanazt a húzást végzi, mint a generate_stream, így ugyanazzal a seeddel
    ugyanaz a szöveg jön ki, mint az alap módban.
    """
    gen = torch.Generator().manual_seed(args.seed)
    print(f"Prompt: {tok.decode(idx[0].tolist())!r}   ({sampling_label(args, args.temperature)})\n")
    print("p(T=1): a modell saját valószínűsége;  p(húzás): a temperature és a szűrés után")
    print("bizonytalanság: a modell eloszlásának entrópiája bitben (0 = teljesen biztos)\n")
    for step in range(args.explain):
        logits = model.next_token_logits(idx)
        raw = F.softmax(logits, dim=-1)[0].cpu()
        probs = sampling_probs(logits, args.temperature, args.top_k, args.top_p)
        idx_next = torch.multinomial(probs.cpu(), num_samples=1, generator=gen)
        chosen = idx_next.item()
        probs = probs[0].cpu()

        entropy = -(raw * torch.log2(raw.clamp_min(1e-12))).sum().item()
        kept = int((probs > 0).sum())
        tail = tok.decode(idx[0, -20:].tolist()).replace("\n", "↵")
        print(f"{step + 1:>3}. lépés  …{tail!s:<20}  bizonytalanság {entropy:4.2f} bit, "
              f"jelöltek a húzásnál: {kept}")
        top = torch.topk(raw, 5).indices.tolist()
        if chosen not in top:
            top.append(chosen)
        for i in top:
            mark = "  ← kihúzva" if i == chosen else ""
            print(f"        {show(tok.itos[i])!s:>2}   p(T=1) {raw[i]:6.1%}   p(húzás) {probs[i]:6.1%}{mark}")
        idx = torch.cat((idx, idx_next.to(idx.device)), dim=1)
    print("\nA kapott szöveg:\n" + tok.decode(idx[0].tolist()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="gpt10m", help="futás neve (checkpoints/<név>/) vagy egy .pt fájl")
    parser.add_argument("--which", default="best", choices=["best", "last"])
    parser.add_argument("--prompt", default="És monda Isten:", help="kezdőszöveg; a \\n sortörés")
    parser.add_argument("--max-new-tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1908)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--compare", nargs="?", const="0,0.5,0.8,1.0,1.3", default=None,
                        metavar="T1,T2,...", help="több temperature összevetése (alapból: 0,0.5,0.8,1.0,1.3)")
    parser.add_argument("--explain", type=int, default=0, metavar="N", help="az első N lépés magyarázata")
    parser.add_argument("--plain", action="store_true", help="folyó szöveg: versszámok és fejezetcímek nélkül")
    args = parser.parse_args()

    device = pick_device(args.device)
    model, tok, meta = load_model(args.name, device, args.which)
    val = meta.get("val_loss", float("nan"))
    print(f"Modell: {args.name} ({args.which}.pt, {meta.get('step', '?')}. lépés, val loss {val:.4f} = "
          f"{val / math.log(2):.3f} bit/karakter, {model.num_params():,} paraméter)   eszköz: {device}\n")
    idx = encode_prompt(tok, args.prompt.replace("\\n", "\n"), device)

    if args.explain:
        explain(model, tok, idx, args)
    elif args.compare:
        for t in (float(x) for x in args.compare.split(",")):
            print(f"=== {sampling_label(args, t)} " + "=" * 50)
            stream(model, tok, idx, args, t, args.seed)
            print()
    else:
        for i in range(args.num_samples):
            if args.num_samples > 1:
                print(f"=== {i + 1}. minta ({sampling_label(args, args.temperature)}) " + "=" * 40)
            stream(model, tok, idx, args, args.temperature, args.seed + i)
            print()


if __name__ == "__main__":
    main()
