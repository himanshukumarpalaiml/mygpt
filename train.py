import argparse, contextlib, math, time
from dataclasses import asdict
import torch
from model import Config, MyGPT
from textdata import load_text, CharTokenizer

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--warmup", type=int, default=100)
p.add_argument("--eval_every", type=int, default=250)
p.add_argument("--out", default="ckpt.pt")
p.add_argument("--small", action="store_true", help="tiny config for a CPU smoke test")
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

text = load_text()
tok = CharTokenizer(sorted(set(text)))
data = torch.tensor(tok.encode(text))
n = int(0.9 * len(data))
splits = {"train": data[:n], "val": data[n:]}

if args.small:
    cfg = Config(vocab_size=len(tok.chars), block_size=64, d_model=64, n_heads=4, n_kv_heads=2, n_layers=2)
else:
    cfg = Config(vocab_size=len(tok.chars))
model = MyGPT(cfg).to(device)
print(f"device: {device} | parameters: {model.num_params():,} | vocab: {cfg.vocab_size}")

use_cuda = device == "cuda"
amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and amp_dtype == torch.float16)
ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if use_cuda else contextlib.nullcontext()

decay = [q for q in model.parameters() if q.ndim >= 2]
no_decay = [q for q in model.parameters() if q.ndim < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                         {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))

def get_lr(step, lr_min=1e-4):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    prog = (step - args.warmup) / max(1, args.steps - args.warmup)
    return lr_min + 0.5 * (args.lr - lr_min) * (1 + math.cos(math.pi * prog))

def get_batch(split):
    d = splits[split]
    ix = torch.randint(len(d) - cfg.block_size - 1, (args.batch,))
    x = torch.stack([d[i:i + cfg.block_size] for i in ix])
    y = torch.stack([d[i + 1:i + cfg.block_size + 1] for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate(iters=20):
    model.eval()
    out = {}
    for split in ("train", "val"):
        tot = 0.0
        for _ in range(iters):
            x, y = get_batch(split)
            with ctx:
                tot += model(x, y)[1].item()
        out[split] = tot / iters
    model.train()
    return out

best, t0 = float("inf"), time.time()
for step in range(args.steps + 1):
    lr = get_lr(step)
    for g in opt.param_groups:
        g["lr"] = lr

    if step % args.eval_every == 0:
        e = estimate()
        flag = ""
        if e["val"] < best:
            best, flag = e["val"], "  <- saved"
            torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "chars": tok.chars}, args.out)
        print(f"step {step:5d} | lr {lr:.5f} | train {e['train']:.3f} | val {e['val']:.3f} | {time.time()-t0:.0f}s{flag}")
    if step == args.steps:
        break

    x, y = get_batch("train")
    with ctx:
        _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()

print(f"best val loss: {best:.3f}  (checkpoint: {args.out})")