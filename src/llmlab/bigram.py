"""Stage 1: bigram language model, the simplest neural LM baseline."""

import torch
import torch.nn.functional as F
from torch import nn


class BigramLM(nn.Module):
    """Each token directly looks up the logits for the next token.

    forward(idx (B,T), targets (B,T) | None) -> (logits (B,T,V), loss scalar | None)
    generate(idx (B,T), max_new_tokens) -> (B, T + max_new_tokens)
    """

    def __init__(self, vocab_size: int):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)


    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        logits = self.token_embedding_table(idx)  # (B,T,C)
        # print("Scores:")
        # print(logits.detach())
        

        loss = None
        if targets is not None:
            # Reshape logits and targets for loss computation
            B, T, V = logits.shape
            logits_flat = logits.reshape(B * T, V)
            targets_flat = targets.reshape(B * T)

            # Compute cross-entropy loss
            loss = F.cross_entropy(logits_flat, targets_flat)
            if loss is not None:
                        # print("Loss:")
                        # print(loss.item())
                        pass
                    
        return logits, loss


    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        raise NotImplementedError
