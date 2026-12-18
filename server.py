import os, threading
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from model import load_model
#@ is used for a decorator.
#A decorator is a function that modifies or adds behavior to another function or class without changing its original code.
CKPT = os.environ.get("CKPT", "ckpt.pt")
model, tok = load_model(CKPT)
lock = threading.Lock()                       # one generation at a time (see the note below)
app = FastAPI(title="MyGPT")

class GenRequest(BaseModel):
    prompt: str = Field("ROMEO:", min_length=1, max_length=500)
    max_new_tokens: int = Field(200, ge=1, le=500)
    temperature: float = Field(0.8, ge=0.0, le=2.0)
    top_k: int = Field(40, ge=1, le=65)

def encode_or_400(prompt):
    ids = tok.encode(prompt)                   # characters outside the vocabulary are dropped
    if not ids:
        raise HTTPException(400, "prompt has no characters this model knows")
    return ids

@app.get("/health")
def health():
    return {"status": "ok", "params": model.num_params()}

@app.post("/generate")
def generate(req: GenRequest):
    ids = encode_or_400(req.prompt)
    with lock:
        out = model.generate(torch.tensor([ids]), req.max_new_tokens, req.temperature, req.top_k)
    return {"text": tok.decode(out[0].tolist()), "tokens": req.max_new_tokens}

@app.post("/stream")
def stream(req: GenRequest):
    ids = encode_or_400(req.prompt)
    def chunks():
        with lock:                             # released even if the client disconnects
            for t in model.generate_stream(torch.tensor([ids]), req.max_new_tokens,
                                           req.temperature, req.top_k):
                yield tok.decode([t])
    return StreamingResponse(chunks(), media_type="text/plain")