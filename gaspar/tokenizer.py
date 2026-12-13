"""Tokenizálók: karakterszintű (2. fázis), valamint ábécé, szótag és BPE (8. fázis, a fájl második fele).

A neurális háló számokkal dolgozik, ezért a szöveget egész számok sorozatává kell alakítani:
  encode: "Isten" → [30, 62, 63, 49, 58]
  decode: [30, 62, 63, 49, 58] → "Isten"

Karakterszinten minden különböző karakter egy token. A szótár a tanítószöveg karaktereinek
rendezett listája, az azonosító (ID) pedig egyszerűen a karakter helye ebben a listában.
A rendezés miatt a számozás minden futtatásnál ugyanaz.
"""

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


class CharTokenizer:
    type = "char"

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

    @property
    def tokens(self) -> list[str]:
        return self.chars

    def encode(self, text: str) -> list[int]:
        try:
            return [self.stoi[ch] for ch in text]
        except KeyError as e:
            raise ValueError(f"a szótárban nem szereplő karakter: {e.args[0]!r}") from None

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def to_dict(self) -> dict:
        # Listaként mentjük, hogy a JSON-fájl olvasható legyen: egy sor = egy karakter.
        return {"type": "char", "vocab_size": self.vocab_size, "chars": self.chars}

    def save(self, path: Path) -> None:
        data = self.to_dict()
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("type") != "char":
            raise ValueError(f"nem karakterszintű szótár: {path}")
        return cls(data["chars"])


# ---------------------------------------------------------------------------------------------
# 8. fázis: nagyobb egységek. Mindhárom új tokenizáló közös alapja a SegmentTokenizer:
#   - a szótár tokenek (szövegdarabok) listája, az azonosító a token helye a listában;
#   - a kódolás a szöveget szövegdarabokra vágja, és mindegyikhez kikeresi az azonosítót;
#   - a dekódolás egyszerűen összefűzi a darabokat.
# Mivel a kódolás csak *feldarabolja* a szöveget (semmit nem hagy el, nem ír át), a dekódolás
# mindig betűre pontosan visszaadja az eredetit: decode(encode(x)) == x.
# ---------------------------------------------------------------------------------------------


# A magyar ábécé kettős betűi, plusz a forrás régies cz-je; a dzs nem kell (a szövegben nincs).
DIGRAPHS = ["cs", "cz", "dz", "gy", "ly", "ny", "sz", "ty", "zs"]
VOWELS = set("aáeéiíoóöőuúüűAÁEÉIÍOÓÖŐUÚÜŰ")

# Előzetes darabolás (BPE és szótag): egy szó a betűivel és az esetleges előtte álló szóközzel
# (" Isten"), egy számjegysor ("16"), vagy bármely más egyetlen karakter (írásjel, sortörés).
# A tokenek ezeken a darabokon belül maradnak: szóhatáron át nem vonunk össze.
# A [^\W\d_] a Python nyelvén „betű” (minden ékezetes betűt is beleértve).
CHUNK_RE = re.compile(r" ?[^\W\d_]+|\d+|.", re.S)


def show_token(token: str) -> str:
    """Olvasható alak: a szóköz ␣, a sortörés ⏎."""
    return token.replace(" ", "␣").replace("\n", "⏎")


class SegmentTokenizer:
    """Közös alap: a szótár szövegdarabok listája, a dekódolás összefűzés."""

    type = "segment"

    def __init__(self, tokens: list[str]):
        self.tokens = list(tokens)
        self.chars = sorted(t for t in set(self.tokens) if len(t) == 1)
        self.stoi = {}  # karakter → azonosító (a generáló szkriptek a sortöréshez és a prompthoz használják)
        for i, t in enumerate(self.tokens):
            if len(t) == 1:
                self.stoi.setdefault(t, i)

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    @property
    def itos(self) -> dict[int, str]:
        return dict(enumerate(self.tokens))

    def decode(self, ids) -> str:
        return "".join(self.tokens[int(i)] for i in ids)

    def pieces(self, text: str) -> list[str]:
        """A kódolás szövegdarabokként (szemléltetéshez)."""
        return [self.tokens[i] for i in self.encode(text)]

    def to_dict(self) -> dict:
        return {"type": self.type, "vocab_size": self.vocab_size, "tokens": self.tokens}

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")


class AlphabetTokenizer(SegmentTokenizer):
    """„Ábécé-tokenizáló”: a magyar ábécé betűi, vagyis a kettős betűk (cs, gy, sz …) egy tokenként.

    Mohó bontás balról jobbra: ha a következő két karakter kettős betű, az egy token, különben egy
    karakter. Ismert tévedései: morfémahatáron (igaz+ság → iga-zs-ág) és a hosszú mássalhangzónál
    (asszony → a-s-sz-o-ny, a második sz egy hosszú hang része).
    """

    type = "alphabet"

    def __init__(self, tokens: list[str]):
        super().__init__(tokens)
        self.index = {t: i for i, t in enumerate(self.tokens)}
        digraphs = sorted((t for t in self.tokens if len(t) == 2), key=lambda t: (-len(t), t))
        self.pattern = re.compile("|".join(map(re.escape, digraphs)) + "|.", re.S)

    @classmethod
    def build(cls, text: str) -> "AlphabetTokenizer":
        """A karakterek, plusz a kettős betűk minden alakja (cs, Cs, CS), amely előfordul a szövegben."""
        variants = [v for d in DIGRAPHS for v in (d, d.capitalize(), d.upper()) if v in text]
        return cls(sorted(set(text)) + variants)

    def split_letters(self, word: str) -> list[str]:
        return self.pattern.findall(word)

    def encode(self, text: str) -> list[int]:
        try:
            return [self.index[p] for p in self.pattern.findall(text)]
        except KeyError as e:
            raise ValueError(f"a szótárban nem szereplő karakter: {e.args[0]!r}") from None


def syllabify(word: str, split_letters) -> list[str]:
    """Egy szó (az előtte álló szóközzel együtt) szótagokra bontása, a magyar elválasztás alapszabálya szerint.

    - minden szótagban egy magánhangzó van;
    - két magánhangzó közti egyetlen mássalhangzó a következő szótaghoz kerül (ha-za);
    - több mássalhangzóból csak az utolsó kerül át (asz-tal, kard-dal);
    - a kettős betű egy hang (ma-gya-rok), a hosszú kettős betű írott alakja szerint bontunk (as-szony).
    A szó eleji és végi mássalhangzók az első, illetve az utolsó szótaghoz tartoznak.
    Ami nem tudható ebből a szabályból: az összetételek és az igekötők határa (meg-ér-te → me-gér-te).
    """
    letters = split_letters(word)
    vowels = [i for i, u in enumerate(letters) if u in VOWELS]
    if len(vowels) <= 1:
        return [word]
    cuts = []
    for a, b in zip(vowels, vowels[1:]):
        consonants = b - a - 1
        cuts.append(b if consonants == 0 else b - 1)  # a vágás előtti betű még az előző szótagé
    bounds = [0] + cuts + [len(letters)]
    return ["".join(letters[s:e]) for s, e in zip(bounds, bounds[1:])]


class SyllableTokenizer(SegmentTokenizer):
    """Szótag-tokenizáló: a szótár az összes karakter + a leggyakoribb szótagok (és számok).

    A szótagok kis- és nagybetűs alakja külön token, és a szó első szótaga a szó előtti szóközt is
    tartalmazza (" Is"-ten), ugyanúgy, mint a BPE-nél. A szótárban nem szereplő szótag betűkre bomlik.
    """

    type = "syllable"

    def __init__(self, tokens: list[str]):
        super().__init__(tokens)
        self.index = {t: i for i, t in enumerate(self.tokens)}
        self.alphabet = AlphabetTokenizer(self.chars + [v for d in DIGRAPHS for v in (d, d.capitalize(), d.upper())])
        self.cache: dict[str, list[int]] = {}

    @staticmethod
    def units(text: str, split_letters) -> list[str]:
        """A szöveg szótagokra, számokra és egyéb karakterekre bontva (még szótár nélkül)."""
        out = []
        for chunk in CHUNK_RE.findall(text):
            if chunk.strip() and not chunk.strip()[0].isalpha():
                out.append(chunk)  # számjegysor vagy írásjel
            elif chunk[-1].isalpha():
                out.extend(syllabify(chunk, split_letters))
            else:
                out.append(chunk)  # egyetlen szóköz vagy sortörés
        return out

    @classmethod
    def build(cls, text: str, vocab_size: int) -> "SyllableTokenizer":
        chars = sorted(set(text))
        split = AlphabetTokenizer.build(text).split_letters
        counts = Counter(u for u in cls.units(text, split) if len(u) > 1)
        frequent = [u for u, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
        return cls(chars + frequent[: vocab_size - len(chars)])

    def encode(self, text: str) -> list[int]:
        ids = []
        for chunk in CHUNK_RE.findall(text):
            cached = self.cache.get(chunk)
            if cached is None:
                cached = []
                for unit in self.units(chunk, self.alphabet.split_letters):
                    if unit in self.index:
                        cached.append(self.index[unit])
                    else:  # ritka szótag: betűnként
                        try:
                            cached.extend(self.index[ch] for ch in unit)
                        except KeyError as e:
                            raise ValueError(f"a szótárban nem szereplő karakter: {e.args[0]!r}") from None
                self.cache[chunk] = cached
            ids.extend(cached)
        return ids


class BPETokenizer(SegmentTokenizer):
    """Byte Pair Encoding – itt karakterekből indulva („character pair encoding”).

    Tanítás: a szótár kezdetben a tanítószöveg karakterei. Ezután újra és újra megkeressük a
    leggyakoribb szomszédos tokenpárt, és összevonjuk egy új tokenné, amíg a szótár el nem éri a
    kívánt méretet. Az összevonások sorrendje (a rangjuk) a tokenizáló lényege.
    Kódolás: egy szódarabban mindig a legkisebb rangú (legkorábban tanult) összevonható párt vonjuk
    össze, amíg van ilyen – így a kódolás ugyanazt az utat járja be, mint a tanítás.
    BPE-dropout (Provilkov és tsai, 2020): kódoláskor minden lehetséges összevonást p valószínűséggel
    kihagyunk, így ugyanaz a szó tanításonként másképp bomlik.
    """

    type = "bpe"

    def __init__(self, chars: list[str], merges: list[tuple[int, int]]):
        tokens = list(chars)
        for a, b in merges:
            tokens.append(tokens[a] + tokens[b])
        super().__init__(tokens)
        self.base = list(chars)
        self.merges = [tuple(m) for m in merges]
        self.ranks = {pair: rank for rank, pair in enumerate(self.merges)}  # pár → rang (= új id - alap)
        self.char_index = {ch: i for i, ch in enumerate(chars)}
        self.cache: dict[str, list[int]] = {}

    @classmethod
    def train(cls, text: str, vocab_size: int, verbose: bool = False) -> "BPETokenizer":
        chars = sorted(set(text))
        index = {ch: i for i, ch in enumerate(chars)}
        chunk_counts = Counter(CHUNK_RE.findall(text))
        words = [[index[ch] for ch in w] for w in chunk_counts]
        freqs = list(chunk_counts.values())

        # Kiinduló párszámlálás; „where” megmondja, melyik szavakban fordul elő az adott pár.
        pair_counts: Counter = Counter()
        where = defaultdict(set)
        for wi, (w, f) in enumerate(zip(words, freqs)):
            for pair in zip(w, w[1:]):
                pair_counts[pair] += f
                where[pair].add(wi)

        merges = []
        next_id = len(chars)
        while next_id < vocab_size and pair_counts:
            # A leggyakoribb pár; holtversenynél a kisebb azonosítójú (így a tanítás determinisztikus).
            best = max(pair_counts, key=lambda p: (pair_counts[p], -p[0], -p[1]))
            if pair_counts[best] < 2:
                break
            merges.append(best)
            for wi in list(where[best]):
                w, f = words[wi], freqs[wi]
                for pair in zip(w, w[1:]):  # a régi párok kivonása
                    pair_counts[pair] -= f
                    if pair_counts[pair] <= 0:
                        del pair_counts[pair]
                merged, i = [], 0
                while i < len(w):
                    if i + 1 < len(w) and (w[i], w[i + 1]) == best:
                        merged.append(next_id)
                        i += 2
                    else:
                        merged.append(w[i])
                        i += 1
                words[wi] = merged
                for pair in zip(merged, merged[1:]):  # az új párok hozzáadása
                    pair_counts[pair] += f
                    where[pair].add(wi)
            where.pop(best, None)
            next_id += 1
        return cls(chars, merges)

    def _merge_chunk(self, chunk: str, dropout: float = 0.0, rng: random.Random | None = None) -> list[int]:
        try:
            ids = [self.char_index[ch] for ch in chunk]
        except KeyError as e:
            raise ValueError(f"a szótárban nem szereplő karakter: {e.args[0]!r}") from None
        base = len(self.base)
        while len(ids) > 1:
            candidates = [
                (self.ranks[pair], i)
                for i, pair in enumerate(zip(ids, ids[1:]))
                if pair in self.ranks and not (dropout and rng.random() < dropout)
            ]
            if not candidates:
                break
            rank = min(candidates)[0]
            positions = {i for r, i in candidates if r == rank}
            merged, i = [], 0
            while i < len(ids):
                if i in positions and i + 1 < len(ids):
                    merged.append(base + rank)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        return ids

    def encode(self, text: str, dropout: float = 0.0, seed: int | None = None) -> list[int]:
        out = []
        if dropout:
            rng = random.Random(seed)
            for chunk in CHUNK_RE.findall(text):
                out.extend(self._merge_chunk(chunk, dropout, rng))
            return out
        for chunk in CHUNK_RE.findall(text):
            cached = self.cache.get(chunk)
            if cached is None:
                cached = self.cache[chunk] = self._merge_chunk(chunk)
            out.extend(cached)
        return out

    def to_dict(self) -> dict:
        return {"type": self.type, "vocab_size": self.vocab_size, "chars": self.base,
                "merges": [list(m) for m in self.merges], "tokens": self.tokens}


def tokenizer_from_dict(data: dict):
    """Bármelyik tokenizáló visszaállítása a mentett (JSON) alakjából."""
    kind = data.get("type")
    if kind == "char":
        return CharTokenizer(data["chars"])
    if kind == "alphabet":
        return AlphabetTokenizer(data["tokens"])
    if kind == "syllable":
        return SyllableTokenizer(data["tokens"])
    if kind == "bpe":
        return BPETokenizer(data["chars"], data["merges"])
    raise ValueError(f"ismeretlen tokenizálótípus: {kind!r}")


def token_lengths(tok) -> list[int]:
    """Hány karakterből áll az egyes tokenek szövege – a bit/karakter méréshez."""
    return [len(t) for t in tok.tokens]


def load_tokenizer_file(path: Path):
    return tokenizer_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
