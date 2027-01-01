"""Character-level decoder with explicit causal self-attention."""
import math
import torch
from torch import nn
if __package__:
    from .lab import RESULTS, sample
else:
    from lab import RESULTS, sample

WIDTH, HEADS, BLOCK = 64, 4, 64


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, WIDTH * 3)
        self.project = nn.Linear(WIDTH, WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.ff = nn.Sequential(nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(),
                                nn.Linear(4 * WIDTH, WIDTH))

    def forward(self, x, show=False):
        batch, length, _ = x.shape
        depth = WIDTH // HEADS
        q, k, v = self.qkv(self.norm1(x)).view(
            batch, length, 3, HEADS, depth
        ).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-2, -1) / math.sqrt(depth)
        future = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
        weights = scores.masked_fill(future, -torch.inf).softmax(-1)
        if show:
            print("Q, K, V shapes:", q.shape, k.shape, v.shape)
            print("Head 1 scaled scores and causal weights (first 5 characters)")
            print(scores[0, 0, :5, :5], weights[0, 0, :5, :5])
            self.weights = weights[0].detach()
        context = (weights @ v).transpose(1, 2).reshape(batch, length, WIDTH)
        x = x + self.project(context)
        return x + self.ff(self.norm2(x))


class Transformer(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token = nn.Embedding(vocab_size, WIDTH)
        self.position = nn.Embedding(BLOCK, WIDTH)
        self.first = Block()
        self.output = nn.Sequential(Block(), nn.LayerNorm(WIDTH), nn.Linear(WIDTH, vocab_size))

    def forward(self, ids, show=False):
        tokens = self.token(ids)
        positions = self.position(torch.arange(ids.size(1), device=ids.device))
        if show:
            print("Token and position embeddings:", tokens.shape, positions.shape)
        return self.output(self.first(tokens + positions, show))


@torch.no_grad()
def demonstrate(model, prompt, encode):
    import matplotlib.pyplot as plt
    print("Prompt:", prompt)
    print("Logits:", model(encode(prompt)[None], show=True).shape)
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout="constrained")
    for i, (ax, matrix) in enumerate(zip(axes.flat, model.first.weights)):
        assert matrix.triu(1).count_nonzero() == 0
        assert torch.allclose(matrix.sum(-1), torch.ones(len(prompt)))
        im = ax.imshow(matrix, cmap="viridis", vmax=1)
        ax.set(title=f"Head {i+1}", xlabel="Key position", ylabel="Query position")
    fig.colorbar(im, ax=axes, label="Attention weight")
    fig.savefig(RESULTS / "attention.png")
    plt.close(fig)


if __name__ == "__main__":
    torch.manual_seed(42)
    prompt = sample()[:BLOCK]
    from lab import passages
    vocab = sorted(set("".join(passages())))
    demonstrate(Transformer(len(vocab)), prompt,
                lambda text: torch.tensor([vocab.index(c) for c in text]))
