import os, sys, time, torch, torch.nn as nn, torch.nn.functional as F
from dataclasses import asdict
from model import MyGPT, Config, load_model
from textdata import load_text, CharTokenizer

class Int8Linear(nn.Module):
    def __init__(self, lin):
        super().__init__()
        w = lin.weight.data.float()                                   # (out, in)
        s = (w.abs().amax(dim=1, keepdim=True) / 127).clamp(min=1e-8)  # one scale per row
        self.register_buffer("q", torch.round(w / s).clamp(-127, 127).to(torch.int8))
        self.register_buffer("s", s)
    def forward(self, x):
        return F.linear(x, (self.q.float() * self.s).to(x.dtype))     # dequantize on the fly

def quantize_model(model):
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Linear):
            setattr(model, name, Int8Linear(child))
        else:
            quantize_model(child)
    return model

def load_int8(path="ckpt_int8.pt"):
    ck = torch.load(path, map_location="cpu")
    model = quantize_model(MyGPT(Config(**ck["cfg"])))
    model.load_state_dict(ck["model"])
    model.eval()
    return model, CharTokenizer(ck["chars"])

def val_loss(model, tok, block_size, n_batches=50, batch=32):
    data = torch.tensor(tok.encode(load_text()))
    val = data[int(0.9 * len(data)):]
    g = torch.Generator().manual_seed(1)                   # same batches every call = fair comparison
    tot = 0.0
    with torch.no_grad():
        for _ in range(n_batches):
            ix = torch.randint(len(val) - block_size - 1, (batch,), generator=g)
            x = torch.stack([val[i:i + block_size] for i in ix])
            y = torch.stack([val[i + 1:i + block_size + 1] for i in ix])
            tot += model(x, y)[1].item()
    return tot / n_batches

if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "ckpt.pt"
    model, tok = load_model(src)
    bs = model.cfg.block_size
    base = val_loss(model, tok, bs)

    quantize_model(model)
    q = val_loss(model, tok, bs)
    torch.save({"model": model.state_dict(), "cfg": asdict(model.cfg), "chars": tok.chars}, "ckpt_int8.pt")

    mb = lambda p: os.path.getsize(p) / 1e6
    print(f"val loss  fp32: {base:.4f} | int8: {q:.4f} | diff: {q - base:+.4f}")
    print(f"file size fp32: {mb(src):.2f} MB | int8: {mb('ckpt_int8.pt'):.2f} MB")

    m2, _ = load_int8("ckpt_int8.pt")                      # prove the saved file reloads
    print("reload val loss:", round(val_loss(m2, tok, bs), 4))