import math
from dataclasses import dataclass
import torch, torch.nn as nn, torch.nn.functional as F
from textdata import CharTokenizer


@dataclass
class Config:
    vocab_size: int = 65
    block_size: int = 256
    d_model: int = 256
    n_heads: int = 8
    n_kv_heads: int = 4
    n_layers: int = 6


def rope_angles(T, d_k, start=0, device=None, base=10000.0):
    i = torch.arange(0, d_k, 2, device=device).float()
    theta = base ** (-i / d_k)
    pos = torch.arange(start, start + T, device=device).float()
    ang = torch.outer(pos, theta)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):  # x: (B, heads, T, d_k)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[None, None], sin[None, None]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
    return out.type_as(x)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()  # normalize in FP32 for stability
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * self.g).type_as(x)


class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class GQAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads):
        super().__init__()
        assert n_heads % n_kv_heads == 0
        self.h, self.kv, self.d_k = n_heads, n_kv_heads, d_model // n_heads
        self.wq = nn.Linear(d_model, n_heads * self.d_k, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.d_k, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.d_k, bias=False)
        self.wo = nn.Linear(n_heads * self.d_k, d_model, bias=False)

    def forward(self, x, cache=None):
        B, T, _ = x.shape
        start = cache["k"].shape[2] if (cache is not None and "k" in cache) else 0
        q = self.wq(x).view(B, T, self.h, self.d_k).transpose(1, 2)
        k = self.wk(x).view(B, T, self.kv, self.d_k).transpose(1, 2)
        v = self.wv(x).view(B, T, self.kv, self.d_k).transpose(1, 2)

        cos, sin = rope_angles(T, self.d_k, start=start, device=x.device)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if cache is not None:  # cache stores the SMALL k and v
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v

        g = self.h // self.kv
        k, v = k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1)

        S = k.shape[2]
        scores = q @ k.transpose(-2, -1) / self.d_k**0.5
        mask = torch.ones(T, S, device=x.device).triu(diagonal=S - T + 1).bool()
        scores = scores.masked_fill(mask, float("-inf"))
        y = (F.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(B, T, -1)
        return self.wo(y)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.n1, self.attn = RMSNorm(d), GQAttention(d, cfg.n_heads, cfg.n_kv_heads)
        self.n2, self.mlp = RMSNorm(d), SwiGLU(d, int(8 * d / 3))

    def forward(self, x, cache=None):
        x = x + self.attn(self.n1(x), cache)
        return x + self.mlp(self.n2(x))


def sample(logits, temperature, top_k):
    if temperature == 0:
        return logits.argmax(-1, keepdim=True)
    logits = logits / temperature
    if top_k:
        v, _ = logits.topk(min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = float("-inf")
    return torch.multinomial(F.softmax(logits, dim=-1), 1)


class MyGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init)
        for blk in self.blocks:  # damp the residual-path outputs
            for w in (blk.attn.wo.weight, blk.mlp.w2.weight):
                nn.init.normal_(w, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, caches=None):
        x = self.tok(idx)
        for i, blk in enumerate(self.blocks):
            x = blk(x, None if caches is None else caches[i])
        logits = self.head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate_stream(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        self.eval()
        bs = self.cfg.block_size
        caches = [{} for _ in self.blocks]
        logits, _ = self(idx[:, -bs:], caches=caches)  # prefill
        for _ in range(max_new_tokens):
            nxt = sample(logits[:, -1], temperature, top_k)
            idx = torch.cat([idx, nxt], dim=1)
            yield nxt.item()  # hand the token out immediately
            if caches[0]["k"].shape[2] >= bs:  # context full: re-prefill the recent half
                caches = [{} for _ in self.blocks]
                logits, _ = self(idx[:, -bs // 2:], caches=caches)
            else:
                logits, _ = self(nxt, caches=caches)  # decode: one token only

    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        out = idx
        for t in self.generate_stream(idx, max_new_tokens, temperature, top_k):
            out = torch.cat([out, torch.tensor([[t]], device=idx.device)], dim=1)
        return out


def load_model(path="ckpt.pt", device="cpu"):
    ck = torch.load(path, map_location=device)
    model = MyGPT(Config(**ck["cfg"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, CharTokenizer(ck["chars"])