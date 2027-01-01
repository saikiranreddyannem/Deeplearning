import argparse
import torch
import matplotlib.pyplot as plt
from lab import passages, sample, RESULTS
from transformer import Transformer, BLOCK, demonstrate


def main(steps):
    torch.manual_seed(42)
    torch.set_num_threads(4)
    corpus = list(passages())
    text = "\n\n".join(corpus)
    vocab = sorted(set(text))
    lookup = {c: i for i, c in enumerate(vocab)}

    def encode(s):
        return torch.tensor([lookup[c] for c in s])

    # Schedule every paragraph before repeating any, with a fresh window per visit.
    import random
    rng = random.Random(42)
    if steps * 16 < len(corpus):
        raise ValueError("Use at least 563 steps so every training passage is visited.")
    schedule = []
    while len(schedule) < steps * 16:
        schedule.extend(rng.sample(corpus, len(corpus)))
    model = Transformer(len(vocab))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    losses = []
    for step in range(steps):
        windows = []
        for passage in schedule[step * 16:(step + 1) * 16]:
            start = rng.randrange(max(1, len(passage) - BLOCK))
            windows.append(encode(passage[start:start + BLOCK + 1].ljust(BLOCK + 1)))
        batch = torch.stack(windows)
        logits = model(batch[:, :-1])
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if step % 100 == 0 or step == steps - 1:
            print("Step", step + 1, "loss", loss.item())

    checkpoint = RESULTS / "decoder.tmp"
    torch.save({"weights": model.state_dict(), "vocab": vocab, "steps": steps,
                "loss": losses[-1], "passages": len(corpus)}, checkpoint)
    checkpoint.replace(RESULTS / "decoder.pt")
    plt.plot(range(1, steps + 1), losses)
    plt.xlabel("Training step")
    plt.ylabel("Next-character cross entropy")
    plt.savefig(RESULTS / "generation_loss.png")
    plt.close()
    model.eval()
    prompt = sample()[:BLOCK]
    demonstrate(model, prompt, encode)
    ids = encode(prompt)[None]
    with torch.no_grad():
        for _ in range(200):
            probabilities = (model(ids[:, -BLOCK:])[:, -1] / 0.8).softmax(-1)
            ids = torch.cat([ids, torch.multinomial(probabilities, 1)], dim=1)
    output = "".join(vocab[i] for i in ids[0].tolist())
    print(output)
    (RESULTS / "generation.txt").write_text(output, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000)
    main(parser.parse_args().steps)
