import os, urllib.request

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

def load_text(path="input.txt"):
    if not os.path.exists(path):
        urllib.request.urlretrieve(URL, path)
    with open(path, encoding="utf-8") as f:
        return f.read()

class CharTokenizer:
    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for c, i in self.stoi.items()}

    def encode(self, s):
        return [self.stoi[c] for c in s if c in self.stoi]   # silently skip unknown characters

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)
        