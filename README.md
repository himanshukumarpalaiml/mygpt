# MyGPT: a small language model, built, trained, quantized, and served from scratch

A decoder-only transformer written in plain PyTorch (no HuggingFace model code), trained on Tiny Shakespeare, served through a streaming FastAPI endpoint, tested with pytest, and packaged with Docker.

**Live demo:** https://mygpt-lju5.onrender.com/docs  (free tier: the first request after idle takes about a minute to wake up)

## What's inside

| Part | Implementation |
|---|---|
| Tokenizer | Character-level, vocabulary of 65 |
| Attention | Grouped-query attention (8 query heads, 4 KV heads) with a KV cache |
| Position | Rotary embeddings (RoPE) |
| Normalization / MLP | RMSNorm, SwiGLU |
| Size | 4,358,912 parameters (6 layers, d_model 256, context 256) |
| Training | AdamW, warmup + cosine decay, gradient clipping, FP16 mixed precision with loss scaling on a free Colab T4 |
| Sampling | Temperature and top-k |
| Serving | FastAPI with `/generate` and `/stream`, input validation, a lock for safe concurrency |
| Quality checks | pytest suite (health, length, determinism, validation) |
| Compression | Per-row int8: TODO_FP32_MB MB to TODO_INT8_MB MB, validation loss TODO_FP32_LOSS to TODO_INT8_LOSS |
| Packaging | Docker (CPU-only PyTorch image) |

## Results
- Best validation loss: ** 1.539 ** at step 96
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

The model has learned spelling, punctuation, line breaks, and speaker labels, but not meaning. That is expected for a 4.4M-parameter character model.

## Architecture

```
text -> characters -> token IDs
     -> token embedding
     -> 6 x [ RMSNorm -> grouped-query attention (RoPE, KV cache) -> + residual
              RMSNorm -> SwiGLU MLP                                -> + residual ]
     -> RMSNorm -> linear head -> next-character probabilities
```

### Parameter count

| Component | Count |
|---|---|
| Attention per layer (Wq, Wk, Wv, Wo) | 196,608 |
| SwiGLU MLP per layer (hidden size 682) | 523,776 |
| Norms per layer | 512 |
| 6 layers total | 4,325,376 |
| Token embedding + output head + final norm | 33,536 |
| **Total** | **4,358,912** |

### Why grouped-query attention matters here

The KV cache stores keys and values for every earlier token. With 4 KV heads instead of 8, this model stores 6 KB per token in FP32 (2 x 6 layers x 4 heads x 32 dims x 4 bytes) instead of 12 KB. The saving matters much more in large models, where the cache is gigabytes per user.

## API

Interactive documentation is available at `/docs`.

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Returns `{"status": "ok", "params": 4358912}` |
| `/generate` | POST | Returns the full generated text as JSON |
| `/stream` | POST | Streams characters as they are generated |

Request body for `/generate` and `/stream`:

| Field | Default | Allowed range |
|---|---|---|
| `prompt` | `"ROMEO:"` | 1 to 500 characters |
| `max_new_tokens` | 200 | 1 to 500 |
| `temperature` | 0.8 | 0 to 2 (0 is greedy and deterministic) |
| `top_k` | 40 | 1 to 65 |

Prompts with no characters the model knows return HTTP 400. Out-of-range values return HTTP 422.

```bash
curl -N -X POST https://mygpt-lju5.onrender.com/stream \
     -H "Content-Type: application/json" \
     -d '{"prompt": "ROMEO:", "max_new_tokens": 200}'
```

## Run it locally

```bash
git clone https://github.com/himanshukumarpalaiml/mygpt.git
cd mygpt
pip install -r requirements.txt
uvicorn server:app --port 8000
```

The trained checkpoint (`ckpt.pt`, about 17 MB) is included in the repository, so the server runs right after cloning.

## Run with Docker

```bash
docker build -t mygpt .
docker run --rm -p 8000:8000 mygpt
curl localhost:8000/health
```

## Train it yourself

```bash
python train.py                                            # full model, on a GPU
python train.py --small --steps 100 --out ckpt_smoke.pt    # CPU smoke test (also needed by the tests)
python generate.py "ROMEO:"                                # sample from ckpt.pt
```

Training setup: Tiny Shakespeare (about 1.1M characters, 90/10 train/validation split), batch size 64, context 256, 3,000 steps (about 49M tokens, or roughly 49 passes over the training text), peak learning rate 1e-3 with 100 warmup steps and cosine decay to 1e-4, AdamW with betas (0.9, 0.95) and weight decay 0.1 on weight matrices only, gradient clipping at 1.0. The checkpoint with the **best validation loss** is saved, not the last one, because the model sees the same small dataset many times and can start memorizing it.

## Test it

```bash
python train.py --small --steps 100 --out ckpt_smoke.pt   # creates the small test model
pytest -q
```

## Quantize it

```bash
python quantize.py ckpt.pt
```

Compresses every linear layer to int8 with one scale per output row (scale = max absolute weight / 127), reports the validation loss before and after, and checks that the saved file reloads.

## Project structure

```
mygpt/
├── model.py         # architecture, KV-cache generation, sampling, checkpoint loading
├── textdata.py      # dataset download and character tokenizer
├── train.py         # training loop (mixed precision, schedule, clipping, best-val checkpoint)
├── generate.py      # command-line text generation
├── quantize.py      # int8 quantization and evaluation
├── server.py        # FastAPI app: /health, /generate, /stream
├── tests/           # pytest suite for the API
├── Dockerfile       # CPU-only image
├── ckpt.pt          # trained weights
└── requirements.txt
```

## Limitations (honest)

- It is a character-level model with 4.4M parameters, so the text is Shakespeare-flavored rather than coherent.
- One generation runs at a time (a lock protects the model). Real concurrency needs continuous batching, as in vLLM.
- The int8 version here saves memory and disk, not time, because there are no fused int8 kernels.
- The context window is 256 characters. When it fills up, generation re-reads the most recent half.
- The free hosting tier is slow and sleeps when idle.

## What I learned

TODO_WHAT_I_LEARNED: write 2 or 3 sentences in your own words. For example: what the best validation step taught you about overfitting, what the KV cache changed about generation speed, or what surprised you when you deployed the model.

## What's next

I am building on this with embeddings, vector search, and retrieval-augmented generation (RAG), then an agent project with tool use and fine-tuning.

## Author

Himanshu Kumar, https://github.com/himanshukumarpalaiml