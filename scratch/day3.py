import math

import torch
import torch.nn.functional as F
from torch import nn

# Ex 2: predict the shape first, then check
A = torch.tensor([[1., 2., 3.], [0., 1., 0.]])
B = torch.tensor([[4., 1.], [0., 1.], [-1., 0.]])
print("A @ B =\n", A @ B)

# Ex 3: predict the shape first, then check
logits = torch.tensor([2.0, 1.0, 0.0])  # shape (3,): one prediction over 3 tokens {a, b, c}
probs = F.softmax(logits, dim=-1)
print("Probs =\n", probs)

# Ex 4: cross-entropy. Compute by hand with math.log, then with F.cross_entropy
print("hand, target a:", -math.log(0.665))
print("torch, target a:", F.cross_entropy(logits.unsqueeze(0), torch.tensor([0])))
print("torch, target c:", F.cross_entropy(logits.unsqueeze(0), torch.tensor([2])))
print("zero logits:", F.cross_entropy(torch.zeros(1, 3), torch.tensor([0])), " vs ln(3):", math.log(3))


# Ex 5: embedding = row lookup
W = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
one_hot = F.one_hot(torch.tensor(2), num_classes=3).float()
print("one_hot @ W:", one_hot @ W)
emb = nn.Embedding(3, 2)
emb.weight.data = W
print("embedding(2):", emb(torch.tensor([2])))