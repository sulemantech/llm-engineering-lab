import torch
from llmlab.bigram import BigramLM

model = BigramLM(vocab_size=3)

# c=0, a=1, t=2
idx = torch.tensor([[0, 1, 2]])      # c, a, t
targets = torch.tensor([[1, 2, 1]])  # a, t, a

# The optimizer adjusts the trainable numbers in the model's table.
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

print("\n--- Before training ---")
logits, loss = model(idx, targets)
print("Loss before:", loss.item())

# Train on the same examples 100 times.
for step in range(100):
    logits, loss = model(idx, targets)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# Check the updated model.
print("\n--- After 100 training steps ---")
logits, loss = model(idx, targets)
print("Loss after:", loss.item())