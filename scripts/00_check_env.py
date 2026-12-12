"""0. fázis: a környezet ellenőrzése.

Mit csinál?
  1. Kiírja a Python és a PyTorch verzióját.
  2. Megnézi, elérhető-e az Apple GPU (MPS = Metal Performance Shaders).
  3. Összeméri egy nagy mátrixszorzás idejét CPU-n és GPU-n.

Miért a mátrixszorzás?
  Egy neurális háló tanításának szinte teljes számítási ideje mátrixszorzás.
  Ha ez gyors, a tanítás is gyors lesz. A mérés megmutatja, mennyit nyerünk a GPU-val.

Futtatás:
  uv run scripts/00_check_env.py
"""

import platform
import time

import torch


def pick_device() -> str:
    """A legjobb elérhető eszköz kiválasztása: Apple GPU, NVIDIA GPU vagy CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def sync(device: str) -> None:
    """Megvárja, amíg a GPU befejezi a munkát.

    A GPU-műveletek aszinkronok: a Python azonnal továbblép, a GPU pedig a háttérben dolgozik.
    Időméréskor ezért meg kell várni a végét, különben csak a feladat kiadását mérnénk.
    """
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def benchmark_matmul(device: str, n: int = 4096, repeats: int = 10) -> float:
    """n×n-es mátrixok szorzása; visszaadja a teljesítményt GFLOP/s-ban.

    Egy n×n-es mátrixszorzás kb. 2·n³ lebegőpontos művelet (minden kimeneti elemhez
    n szorzás és n összeadás kell).
    """
    a = torch.randn(n, n, device=device)
    b = torch.randn(n, n, device=device)

    # Bemelegítés: az első futás lassabb (memóriafoglalás, a GPU-kód előkészítése).
    for _ in range(2):
        a @ b
    sync(device)

    start = time.perf_counter()
    for _ in range(repeats):
        a @ b
    sync(device)
    elapsed = time.perf_counter() - start

    flops = 2 * n**3 * repeats
    return flops / elapsed / 1e9


def main() -> None:
    print(f"Python:  {platform.python_version()}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Gép:     {platform.machine()} / {platform.system()} {platform.release()}")

    device = pick_device()
    print(f"Eszköz:  {device}")
    if device == "cpu":
        print("Figyelem: nincs GPU, a tanítás lassú lesz.")

    print("\nMátrixszorzás (4096×4096, float32):")
    cpu = benchmark_matmul("cpu")
    print(f"  CPU: {cpu:8.0f} GFLOP/s")
    if device != "cpu":
        gpu = benchmark_matmul(device)
        print(f"  GPU: {gpu:8.0f} GFLOP/s  (~{gpu / cpu:.1f}× gyorsabb)")


if __name__ == "__main__":
    main()
