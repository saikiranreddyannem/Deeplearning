import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from lab import ROOT, RESULTS


def fit(model, tokenizer, train, val, name, epochs, evaluate):
    # Update the last encoder layer and task head for affordable CPU fine-tuning.
    model.bert.requires_grad_(False)
    model.bert.encoder.layer[-1].requires_grad_(True)
    head = model.classifier if name == "ner" else model.qa_outputs
    optimizer = torch.optim.AdamW([
        {"params": model.bert.encoder.layer[-1].parameters(), "lr": 3e-5},
        {"params": head.parameters(), "lr": 1e-3}
    ])
    history = []
    for epoch in range(epochs):
        losses = []
        for training, examples in [(True, train), (False, val)]:
            model.train(training)
            total = 0
            with torch.set_grad_enabled(training):
                for batch in DataLoader(examples, batch_size=4, shuffle=training):
                    if name == "ner":
                        labels = batch.pop("labels")
                        logits = model(**batch).logits
                        # Reduce the effect of frequent O words.
                        weights = logits.new_ones(logits.size(-1))
                        weights[0] = 0.1
                        loss = torch.nn.functional.cross_entropy(
                            logits.flatten(0, 1), labels.flatten(), weight=weights)
                    else:
                        loss = model(**batch).loss
                    if training:
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    total += loss.item() * len(batch["input_ids"])
            losses.append(total / len(examples))
        history.append(losses)
        print("Epoch", epoch + 1, "train / validation loss", losses, flush=True)
    with torch.no_grad():
        evaluate(model, tokenizer, val)
    plt.plot(range(1, epochs + 1), history, marker="o")
    plt.legend(["Train", "Validation"])
    plt.xlabel("Epoch")
    plt.ylabel("Mean batch loss (weighted by batch size)")
    plt.savefig(RESULTS / f"{name}_loss.png", bbox_inches="tight")
    plt.close()
    folder = ROOT / "models" / "sample_10000" / name
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
