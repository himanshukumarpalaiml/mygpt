import sys, time, torch
from model import load_model

model, tok = load_model("ckpt.pt")
prompt = sys.argv[1] if len(sys.argv) > 1 else "ROMEO:"
idx = torch.tensor([tok.encode(prompt)])

torch.manual_seed(0)
t = time.time()
out = model.generate(idx, 300, temperature=0.8, top_k=40)
dt = time.time() - t
print(tok.decode(out[0].tolist()))
print(f"\n{300 / dt:.1f} tokens/s")