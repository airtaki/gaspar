"""5. fázis: éles tanítás.

Ami újdonság a 4. fázishoz képest:
  - dropout (a modellben, lásd gaspar/model.py)
  - tanulási ráta: lineáris bemelegítés, utána koszinuszos csökkentés min_lr-ig
  - súlycsökkentés (weight decay) a mátrixokon
  - gradiens-vágás
  - checkpoint: best.pt (a legjobb val loss), last.pt (folytatáshoz, optimalizálóval együtt)
  - napló (log.jsonl) – a görbéket a 09_plot_loss.py rajzolja ki
  - kísérleti kapcsolók (7. fázis): --activation gelu, --tie-weights, --dtype bfloat16
  - bármely tokenizált adatmappa (8. fázis): --data-dir data/tok_bpe1024; BPE-dropout: --bpe-dropout 0.1

Három különleges mód:
  --check-attention   a beépített és a kézzel írt figyelem összevetése (egyezés + sebesség), majd kilép
  --overfit-batch     egyetlen adag bemagolása dropout nélkül: egy működő modellnek ~0 loss-ig kell jutnia
  --resume            a last.pt-ből folytatja a megszakadt tanítást

Futtatás:
  uv run scripts/08_train.py --check-attention
  uv run scripts/08_train.py --overfit-batch
  uv run scripts/08_train.py --name gpt10m              # éles tanítás az alapbeállításokkal
  uv run scripts/08_train.py --name gpt10m --resume
"""

import argparse
import json
import math
import time
from dataclasses import asdict

import torch

from gaspar.checkpoint import load_model
from gaspar.data import ROOT, data_dir, data_meta, get_batch, load_tokenizer, load_tokens, pick_device
from gaspar.evaluate import summarize_run
from gaspar.model import GPT, GPTConfig

CHECKPOINT_DIR = ROOT / "checkpoints"


def sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def get_lr(step: int, args) -> float:
    """Bemelegítés, majd koszinuszos csökkentés.

      lr
      │   ╭──╮
      │  ╱    ╲___
      │ ╱         ╲____
      │╱               ╲______ min_lr
      └──────────────────────── lépés
       warmup        max_steps
    """
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    if step >= args.max_steps:
        return args.min_lr
    progress = (step - args.warmup) / max(1, args.max_steps - args.warmup)
    return args.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (args.lr - args.min_lr)


@torch.no_grad()
def estimate_loss(model, data: dict, args, device: str) -> dict:
    model.eval()  # dropout ki
    out = {}
    for split, tokens in data.items():
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            x, y = get_batch(tokens, args.batch_size, args.block_size, device)
            losses[k] = model(x, y)[1].item()
        out[split] = losses.mean().item()
    model.train()  # dropout vissza
    return out


def check_attention(cfg: GPTConfig, args, data, device: str) -> None:
    """A beépített (sdpa) és a kézzel írt figyelem: ugyanazt adják-e, és melyik gyorsabb?"""
    torch.manual_seed(args.seed)
    manual = GPT(GPTConfig(**{**asdict(cfg), "attention": "manual"})).to(device)
    sdpa = GPT(GPTConfig(**{**asdict(cfg), "attention": "sdpa"})).to(device)
    sdpa.load_state_dict(manual.state_dict())  # azonos súlyok
    x, y = get_batch(data["train"], args.batch_size, args.block_size, device)

    manual.eval(), sdpa.eval()  # dropout nélkül, hogy determinisztikus legyen
    with torch.no_grad():
        lm, loss_m = manual(x, y)
        ls, loss_s = sdpa(x, y)
    print(f"Logitok legnagyobb eltérése: {(lm - ls).abs().max().item():.2e}")
    print(f"Loss: kézi {loss_m.item():.6f}   beépített {loss_s.item():.6f}")

    for name, model in [("kézi", manual), ("beépített", sdpa)]:
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        for i in range(13):  # 3 bemelegítő + 10 mért lépés
            if i == 3:
                sync(device)
                t0 = time.perf_counter()
            _, loss = model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sync(device)
        print(f"  {name:<10} {(time.perf_counter() - t0) / 10 * 1000:7.1f} ms/lépés")


def overfit_batch(model, data, args, device: str) -> None:
    """Egyetlen adag újra és újra. Ha a loss nem megy le közel 0-ra, hiba van a kódban."""
    x, y = get_batch(data["train"], args.batch_size, args.block_size, device)
    opt = model.configure_optimizer(args.lr, 0.0, (0.9, args.beta2))
    for step in range(args.max_steps + 1):
        _, loss = model(x, y)
        if step % 50 == 0:
            print(f"  lépés {step:>4}: loss {loss.item():.4f}", flush=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="gpt", help="a futás neve → checkpoints/<name>/")
    p.add_argument("--device", default="auto")
    p.add_argument("--data-dir", default=None, help="adatmappa (alapból data/prepared), pl. data/frac30")
    p.add_argument("--seed", type=int, default=1908)
    # modell
    p.add_argument("--n-layer", type=int, default=6)
    p.add_argument("--n-head", type=int, default=6)
    p.add_argument("--n-embd", type=int, default=384)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--attention", choices=["sdpa", "manual"], default="sdpa")
    p.add_argument("--activation", choices=["relu", "gelu"], default="relu")
    p.add_argument("--tie-weights", action="store_true", help="közös mátrix a token-beágyazásnak és a kimenetnek")
    # tanítás
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--lr", type=float, default=1e-3, help="csúcs tanulási ráta")
    p.add_argument("--min-lr", type=float, default=1e-4, help="a koszinuszos csökkentés vége")
    p.add_argument("--warmup", type=int, default=200, help="bemelegítő lépések")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--beta2", type=float, default=0.99,
                   help="AdamW β2; kis adagoknál a 0,99 kevésbé zajos, mint az alapértelmezett 0,999")
    p.add_argument("--grad-clip", type=float, default=1.0, help="0 = kikapcsolva")
    p.add_argument("--bpe-dropout", type=float, default=0.0,
                   help="BPE-dropout (8. fázis): a tanítószöveget ennyi valószínűséggel kihagyott összevonásokkal "
                        "kódoljuk újra, --dropout-variants féle változatban; az adagok ezekből jönnek")
    p.add_argument("--dropout-variants", type=int, default=20)
    p.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32",
                   help="a tanítólépés számítási pontossága (vegyes pontosság, autocast); "
                        "a súlyok és a kiértékelés mindig float32")
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--eval-iters", type=int, default=100)
    # különleges módok
    p.add_argument("--resume", action="store_true")
    p.add_argument("--overfit-batch", action="store_true")
    p.add_argument("--check-attention", action="store_true")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    tok = load_tokenizer(args.data_dir)
    data = {"train": load_tokens("train", args.data_dir), "val": load_tokens("val", args.data_dir)}
    # A tanítóadagok forrása. BPE-dropoutnál a tanítószöveg több, véletlenül másképp bontott változata
    # egymás után fűzve: egy véletlen ablak így egy véletlen változatból jön. A train loss becslése és a
    # kiértékelés továbbra is a szokásos (dropout nélküli) kódoláson mér.
    batch_source = data["train"]
    if args.bpe_dropout > 0:
        if tok.type != "bpe":
            raise SystemExit("A --bpe-dropout csak BPE-tokenizálóval használható")
        text = (data_dir(data_meta(args.data_dir)["source"]) / "train.txt").read_text(encoding="utf-8")
        variants = [tok.encode(text, dropout=args.bpe_dropout, seed=args.seed + k) for k in range(args.dropout_variants)]
        batch_source = torch.tensor([i for v in variants for i in v], dtype=torch.long)
        n_tokens = sum(map(len, variants)) / len(variants)
        print(f"BPE-dropout p = {args.bpe_dropout}: {len(variants)} változat, átlagosan {n_tokens:,.0f} token "
              f"(dropout nélkül {len(data['train']):,}), {len(text) / n_tokens:.2f} karakter/token")
    out_dir = CHECKPOINT_DIR / args.name

    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=args.block_size, n_layer=args.n_layer,
                    n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout, attention=args.attention,
                    activation=args.activation, tie_weights=args.tie_weights)

    if args.check_attention:
        return check_attention(cfg, args, data, device)
    if args.overfit_batch:
        cfg.dropout = 0.0
        model = GPT(cfg).to(device)
        print(f"Bemagolási próba: {model.num_params():,} paraméter, egyetlen {args.batch_size}×{args.block_size}-es adag")
        return overfit_batch(model, data, args, device)

    model = GPT(cfg).to(device)
    optimizer = model.configure_optimizer(args.lr, args.weight_decay, (0.9, args.beta2))
    start_step, best_val = 0, float("inf")

    if args.resume:
        ckpt = torch.load(out_dir / "last.pt", map_location=device)
        model = GPT(GPTConfig(**ckpt["config"])).to(device)
        model.load_state_dict(ckpt["model"])
        optimizer = model.configure_optimizer(args.lr, args.weight_decay, (0.9, args.beta2))
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step, best_val = ckpt["step"], ckpt["best_val"]
        torch.set_rng_state(ckpt["rng_state"])  # az adagok sorrendje is onnan folytatódik
        print(f"Folytatás a {start_step}. lépéstől (eddigi legjobb val: {best_val:.4f})")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "log.jsonl").write_text("")

    tokens_per_step = args.batch_size * args.block_size
    print(f"Futás: {args.name}   eszköz: {device}   paraméterek: {model.num_params():,}")
    print(f"Konfiguráció: {asdict(model.cfg)}")
    print(f"{tokens_per_step:,} token/lépés, {args.max_steps} lépés ≈ "
          f"{tokens_per_step * args.max_steps / len(data['train']):.1f} epoch\n")

    def save(path, step, losses):
        torch.save({
            "model": model.state_dict(),
            "config": asdict(model.cfg),
            "vocab": tok.tokens,  # a checkpoint így önmagában is használható (pl. böngészős generáláshoz)
            "tokenizer": tok.to_dict(),
            "step": step,
            "train_loss": losses["train"],
            "val_loss": losses["val"],
            "best_val": best_val,
            "args": vars(args),
            **({"optimizer": optimizer.state_dict(), "rng_state": torch.get_rng_state()} if path.name == "last.pt" else {}),
        }, path)

    t_start = time.perf_counter()
    train_time, t0 = 0.0, time.perf_counter()
    for step in range(start_step, args.max_steps + 1):
        lr = get_lr(step, args)
        for group in optimizer.param_groups:
            group["lr"] = lr

        if step % args.eval_interval == 0 or step == args.max_steps:
            sync(device)
            train_time += time.perf_counter() - t0
            losses = estimate_loss(model, data, args, device)
            marker = ""
            if losses["val"] < best_val:
                best_val = losses["val"]
                save(out_dir / "best.pt", step, losses)
                marker = "  ← legjobb, mentve"
            save(out_dir / "last.pt", step, losses)
            elapsed = time.perf_counter() - t_start
            print(f"  lépés {step:>5}  train {losses['train']:.4f}  val {losses['val']:.4f}  "
                  f"lr {lr:.2e}  [{elapsed / 60:5.1f} perc]{marker}", flush=True)
            with (out_dir / "log.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "train": losses["train"], "val": losses["val"],
                                    "lr": lr, "minutes": elapsed / 60}) + "\n")
            t0 = time.perf_counter()
        if step == args.max_steps:
            break

        x, y = get_batch(batch_source, args.batch_size, args.block_size, device)
        # Vegyes pontosság: a mátrixszorzások bfloat16-ban futnak (gyorsabb, fele memória), a súlyok és a
        # gradiensek float32-ben maradnak. A bfloat16-nak ugyanakkora a számtartománya, mint a float32-nek,
        # csak kevesebb az értékes jegye (~3 tizedesjegy), ezért nem kell hozzá loss-skálázás.
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16, enabled=args.dtype == "bfloat16"):
            _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

    steps_done = args.max_steps - start_step
    print(f"\nTanítási idő: {train_time / 60:.1f} perc ({train_time / max(1, steps_done) * 1000:.0f} ms/lépés)")
    unit = "karakter" if tok.type == "char" else "token"
    print(f"Legjobb val loss: {best_val:.4f} ({best_val / math.log(2):.3f} bit/{unit}) → {out_dir.relative_to(ROOT)}/best.pt")

    # Pontos kiértékelés a teljes validációs szövegen (a kísérletek összehasonlításához).
    summary = summarize_run(out_dir, device, extra={
        "train_minutes": train_time / 60, "ms_per_step": train_time / max(1, steps_done) * 1000})
    print(f"Pontos kiértékelés (teljes val, karakterenként): {summary['val_char']:.4f} nat = "
          f"{summary['val_char'] / math.log(2):.3f} bit/karakter, train {summary['train_char']:.4f}, "
          f"rés {summary['gap_char']:.3f}, csúszóablakos {summary['val_sliding_char']:.4f} "
          f"({summary['chars_per_token']:.2f} karakter/token) → {out_dir.relative_to(ROOT)}/summary.json")

    # Rövid minta a legjobb modellből (részletesebben: scripts/10_generate.py).
    model, tok, _ = load_model(out_dir / "best.pt", device)
    gen = torch.Generator().manual_seed(args.seed)
    context = torch.tensor([[tok.stoi["\n"]]], device=device)
    print("\nMinta a legjobb modellből:\n" + "-" * 60)
    print(tok.decode(model.generate(context, 400, generator=gen)[0].tolist()))
    print("-" * 60)


if __name__ == "__main__":
    main()
