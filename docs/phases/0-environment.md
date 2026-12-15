# 0. fázis – Környezet

**Feladat:** uv, PyTorch MPS, mappaszerkezet. **Szkriptek:** `00_check_env.py`.

- `uv` + `pyproject.toml` + `uv.lock` → reprodukálható környezet.
- Python 3.14 (a PyTorch által támogatott; a gépen lévő 3.15-öt a PyTorch még nem feltétlenül támogatja).
- Függőség csak az, amire épp szükség van (most: `torch`, valamint a `numpy`, mert a PyTorch figyelmeztet, ha hiányzik).
- Számozott `.py` szkriptek notebook helyett: nincs rejtett állapot, git-ben jól követhető.
- Mérés (`00_check_env.py`): 4096×4096-os mátrixszorzás CPU-n ~1,7 TFLOP/s, MPS-en ~15 TFLOP/s (~8,6×).

---

[Fázisok](README.md) · [1. fázis – Adat](1-data.md) →
