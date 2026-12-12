"""Karakterszintű tokenizáló.

A neurális háló számokkal dolgozik, ezért a szöveget egész számok sorozatává kell alakítani:
  encode: "Isten" → [30, 62, 63, 49, 58]
  decode: [30, 62, 63, 49, 58] → "Isten"

Karakterszinten minden különböző karakter egy token. A szótár a tanítószöveg karaktereinek
rendezett listája, az azonosító (ID) pedig egyszerűen a karakter helye ebben a listában.
A rendezés miatt a számozás minden futtatásnál ugyanaz.
"""

import json
from pathlib import Path


class CharTokenizer:
    def __init__(self, chars: list[str]):
        if len(set(chars)) != len(chars):
            raise ValueError("a szótárban ismétlődő karakter van")
        self.chars = list(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}  # string → index
        self.itos = dict(enumerate(self.chars))  # index → string

    @classmethod
    def build(cls, text: str) -> "CharTokenizer":
        """Szótár építése egy szövegből (nálunk: kizárólag a tanítószövegből)."""
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        try:
            return [self.stoi[ch] for ch in text]
        except KeyError as e:
            raise ValueError(f"a szótárban nem szereplő karakter: {e.args[0]!r}") from None

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def save(self, path: Path) -> None:
        # Listaként mentjük, hogy a JSON-fájl olvasható legyen: egy sor = egy karakter.
        data = {"type": "char", "vocab_size": self.vocab_size, "chars": self.chars}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("type") != "char":
            raise ValueError(f"nem karakterszintű szótár: {path}")
        return cls(data["chars"])
