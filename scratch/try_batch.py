import torch
from llmlab.data import get_batch
from llmlab.tokenizer import CharTokenizer

text = open("data/tinyshakespeare.txt", encoding="utf-8").read()
tok = CharTokenizer(text)
data = torch.tensor(tok.encode(text), dtype=torch.long)

x, y = get_batch(data, batch_size=2, block_size=16)
print(repr(tok.decode(x[0].tolist())))
print(repr(tok.decode(y[0].tolist())))
