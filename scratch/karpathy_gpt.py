r"""Build this file step by step while following Karpathy's GPT video.

Run from the project terminal:
    .\.venv\Scripts\python.exe scratch\karpathy_gpt.py

The # %% markers let compatible editors run each section as a cell.
"""

from llmlab.bigram import BigramLM
from pathlib import Path
import torch



# %% 1. Read the existing TinyShakespeare dataset.
# Resolve the path relative to this file, regardless of the terminal folder.
data_path = Path(__file__).resolve().parents[1] / "data" / "tinyshakespeare.txt"
text = data_path.read_text(encoding="utf-8")

print("Number of characters in the dataset:", len(text))
print("\nFirst 1,000 characters:\n")
print(text[:1000])

# %% 2. Find the vocabulary: all distinct characters in the text.
chars = sorted(list(set(text)))
vocab_size = len(chars)

print("\nVocabulary:")
print("".join(chars))
print("Vocabulary size:", vocab_size)

stoi ={c: i for i, c in enumerate(chars)}  # char to index
itos = {i: c for i, c in enumerate(chars)}  # index to char

def encode(s: str) -> list[int]:
    """Encode a string into a list of integers."""
    return [stoi[c] for c in s]

def decode(l: list[int]) -> str:
    """Decode a list of integers back into a string."""
    return "".join([itos[i] for i in l])    

print(encode("hii there"), decode(encode("hii there")))

data = torch.tensor(encode(text),dtype=torch.long)  # Encode the entire dataset into a tensor of integers. 

print ("data size:", data.size())
print(data[:1000])  # Show the first 100 encoded characters.

n = int(0.9*len(data))  # First 90% will be train, rest val
train_data = data[:n]
val_data = data[n:]

print("Training tokens", len(train_data))
print("Validation tokens", len(val_data))

block_size = 8  # Context length: how many characters do we look at to predict the next one?
x = train_data[:block_size]
y = train_data[1:block_size+1]

print("Input IDs:", x.tolist())
print("Target IDs:", y.tolist())

print("Input string:", repr(decode(x.tolist())))
print("Target string:", repr(decode(y.tolist())))

batch_size = 4  # How many independent sequences will we process in parallel?
block_size = 8  # What is the maximum context length for predictions?

def get_batch(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a small batch of data of inputs x and targets y."""
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y

xb, yb = get_batch("train")
print("Batch input shape:", xb.shape)
print("Batch target shape:", yb.shape)

print("First input batch:", repr(decode(xb[0].tolist())))
print("First target batch:", repr(decode(yb[0].tolist())))

model = BigramLM(vocab_size)
logits, loss = model(xb, yb)
print("Logits shape:", logits.shape)
print("Loss:", loss.item())


optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

for step in range(3000):
    # Get a fresh batch of Shakespeare text.
    xb, yb = get_batch("train")

    # Calculate predictions and error.
    logits, loss = model(xb, yb)

    # Update the table.
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 20 == 0:
        print("Step:", step, "Loss:", loss.item())



# Check unseen validation text without updating the weights.
with torch.no_grad():
    losses = []

    for _ in range(100):
        xb, yb = get_batch("val")
        _, loss = model(xb, yb)
        losses.append(loss.item())

print("Average validation loss:", sum(losses) / len(losses))

# Generate text after training has finished.
idx = torch.tensor([encode("c")])

with torch.no_grad():
    for step in range(20):
        logits, _ = model(idx)
        last_logits = logits[:, -1, :]

        # Convert scores into probabilities.
        probs = torch.softmax(last_logits, dim=-1)

        # Randomly choose one token, favoring higher probabilities.
        next_token = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_token), dim=1)

print("Generated text:", decode(idx[0].tolist()))

# A small mask for three token positions.
mask = torch.tril(torch.ones(3, 3))

print("Causal mask:")
print(mask)

