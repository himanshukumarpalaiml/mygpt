import os, sys
os.environ.setdefault("CKPT", "ckpt_smoke.pt")          # fast tiny model for tests
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fastapi.testclient import TestClient
from server import app

client = TestClient(app)

def post(path, **body):
    return client.post(path, json=body)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"

def test_generate_length():                              # character model: 1 token = 1 character
    r = post("/generate", prompt="ROMEO:", max_new_tokens=20)
    assert r.status_code == 200
    assert len(r.json()["text"]) == len("ROMEO:") + 20

def test_stream_length():
    r = post("/stream", prompt="ROMEO:", max_new_tokens=20)
    assert r.status_code == 200 and len(r.text) == 20

def test_greedy_is_deterministic():
    a = post("/generate", prompt="ROMEO:", max_new_tokens=30, temperature=0).json()
    b = post("/generate", prompt="ROMEO:", max_new_tokens=30, temperature=0).json()
    assert a == b

def test_rejects_huge_request():
    assert post("/generate", prompt="x", max_new_tokens=100000).status_code == 422

def test_rejects_unknown_characters():                   # assumes "~" is not in the vocabulary
    assert post("/generate", prompt="~~~").status_code == 400
    