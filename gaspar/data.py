"""A tokenizált adat betöltése és a tanítóadagok (batch-ek) összeállítása."""

import json
from pathlib import Path

import numpy as np
import torch

from gaspar.tokenizer import load_tokenizer_file

ROOT = Path(__file__).resolve().parent.parent
PREPARED_DIR = ROOT / "data" / "prepared"

# Karakterszinten a szótár < 256 elemű, így egy token egy bájton elfér.
# A 8. fázis nagyobb szótárainál uint16 kell; ezt az adatmappa meta.json-ja mondja meg.
TOKEN_DTYPE = np.uint8


def data_dir(path: str | Path | None = None) -> Path:
    """Az adatmappa: alapból data/prepared; relatív útvonal a projekt gyökeréhez képest értendő.

    A 7. fázistól több adatváltozat is lehet (pl. data/frac30 a tanítószöveg 30%-ával),
    ezért a betöltők megkaphatják, melyik mappából olvassanak.
    """
    if path is None:
        return PREPARED_DIR
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def data_meta(directory: str | Path | None = None) -> dict:
    """Az adatmappa meta.json-ja (a 8. fázis tokenizált mappáiban van: tokentípus, karakter- és tokenszám)."""
    path = data_dir(directory) / "meta.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_tokenizer(directory: str | Path | None = None):
    """A mappa tokenizálója: karakterszintű, ábécé, szótag vagy BPE – a vocab.json „type” mezője szerint."""
    path = data_dir(directory) / "vocab.json"
    if not path.exists():
        raise SystemExit("Hiányzik a vocab.json – előbb futtasd: uv run scripts/03_tokenize.py")
    return load_tokenizer_file(path)


def load_tokens(split: str, directory: str | Path | None = None) -> torch.Tensor:
    """A 'train' vagy 'val' halmaz tokenjei egyetlen hosszú, 1 dimenziós tenzorban.

    A PyTorch az indexeléshez és a beágyazási réteghez int64 (long) típust vár,
    ezért a lemezen tárolt bájtokat átalakítjuk.
    """
    path = data_dir(directory) / f"{split}.bin"
    if not path.exists():
        raise SystemExit(f"Hiányzik a {path.name} – előbb futtasd: uv run scripts/03_tokenize.py")
    dtype = np.dtype(data_meta(directory).get("token_dtype", np.dtype(TOKEN_DTYPE).name))
    return torch.from_numpy(np.fromfile(path, dtype=dtype).astype(np.int64))


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: str = "cpu",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Véletlenszerű tanítóadag: batch_size darab, egyenként block_size hosszú szövegrészlet.

    x: a bemenet, y: a cél, vagyis ugyanaz a részlet egy tokennel eltolva.
    Az y[b, t] tehát az a token, ami az x[b, 0..t] után következik.

      szöveg:  K e z d e t b e n
      x:       K e z d e t b e
      y:       e z d e t b e n

    Egy block_size hosszú részlet így block_size darab tanítópéldát tartalmaz:
    „K → e”, „Ke → z”, „Kez → d” stb.
    """
    starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([data[i : i + block_size] for i in starts])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


def pick_device(requested: str = "auto") -> str:
    """'auto' esetén a legjobb elérhető eszköz: Apple GPU (mps), NVIDIA GPU (cuda) vagy CPU."""
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
