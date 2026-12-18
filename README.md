# MyGPT: a small language model, built, trained, quantized, and served from scratch

A decoder-only transformer written in plain PyTorch (no HuggingFace model code),
trained on Tiny Shakespeare, served through a streaming FastAPI endpoint, and
packaged with Docker.

**Live demo:** [MY RENDER URL]/docs  (free tier: the first request after idle takes about a minute to wake up)

## What's inside
| Part | Implementation |
|---|---|
| Tokenizer | character-level, vocabulary of 65 |
| Attention | grouped-query attention (8 query heads, 4 KV heads) with a KV cache |
| Position | rotary embeddings (RoPE) |
| Normalization / MLP | RMSNorm, SwiGLU |
| Size | 4,358,912 parameters (6 layers, d_model 256) |
| Training | AdamW, warmup + cosine decay, grad clipping, [BF16/FP16] mixed precision on a T4 |
| Serving | FastAPI with `/generate` and `/stream`, input validation, tests |

## Results
- Best validation loss: **4.0** at step 250 (random-guess baseline: 4.17)
- CPU generation speed with the KV cache: 29 token per second
- Sample output (temperature 0.8):

```
That's the nose as I miserable my heads;
But one the end my knawing's sire,
Whose money straight thereon thyself in night:
The rote will hold up a fectary.

Nurse:
I'll warrant you; then, before the
```

## Run it
```bash
pip install torch fastapi uvicorn
uvicorn server:app --port 8000
curl -N -X POST localhost:8000/stream -H "Content-Type: application/json" \
     -d '{"prompt": "ROMEO:", "max_new_tokens": 200}'
```
Docker: `docker build -t mygpt . && docker run -p 8000:8000 mygpt`

## Train it
```bash
python train.py                       # about [N] minutes on a free Colab T4
python train.py --small --steps 100 --out ckpt_smoke.pt    # CPU smoke test, also needed by the tests
pytest -q
```

## Limitations (honest)
- Character-level and 4.4M parameters, so the text is Shakespeare-flavored, not coherent.
- One generation at a time (a lock); real concurrency needs continuous batching (vLLM-style).
- int8 here saves memory and disk, not time, because there are no fused int8 kernels.

