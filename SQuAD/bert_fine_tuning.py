"""Extractive QA with BERT. Use the CSV offsets even if an answer occurs twice."""
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
from lab import BERT, RESULTS, rows, LENGTH, TRAIN, VALID
from training import fit


def prepare(tokenizer):
    train, val = [], []
    references = []
    for r in rows():
        enc = tokenizer(r["question"], r["context"], return_offsets_mapping=True,
                        padding="max_length", max_length=LENGTH)
        offsets = enc.pop("offset_mapping")
        start, end = int(r["answer_start"]), int(r["answer_end"])
        context = [i for i, segment in enumerate(enc.sequence_ids()) if segment == 1]
        span = [i for i in context if offsets[i][1] > start and offsets[i][0] < end]
        if not span or offsets[span[0]][0] != start or offsets[span[-1]][1] != end:
            raise ValueError("Answer alignment failed. Rebuild the sample.")
        item = {k: torch.tensor(v) for k, v in enc.items()}
        item["start_positions"] = torch.tensor(span[0])
        item["end_positions"] = torch.tensor(span[-1])
        if r["split"] == "train":
            train.append(item)
        else:
            val.append(item)
            references.append((r, offsets, context))
    assert len(train) == TRAIN and len(val) == VALID
    return train, val, references


def main():
    torch.manual_seed(42)
    torch.set_num_threads(3)
    tokenizer = AutoTokenizer.from_pretrained(BERT)
    train, val, references = prepare(tokenizer)
    model = AutoModelForQuestionAnswering.from_pretrained(BERT)

    def evaluate(model, tokenizer, examples):
        lines = []
        correct = 0
        for item, (r, offsets, context) in zip(examples, references):
            output = model(**{k: v[None] for k, v in item.items() if not k.endswith("positions")})
            scores = output.start_logits[0, :, None] + output.end_logits[0, None, :]
            # Decode only ordered context spans of up to 30 WordPieces.
            i, j = max(((i, j) for i in context for j in context if i <= j < i + 30),
                       key=lambda pair: scores[pair].item())
            guess = r["context"][offsets[i][0]:offsets[j][1]]
            correct += guess == r["answer"]
            lines.extend([r["question"], "Gold: " + r["answer"], "Predicted: " + guess, ""])
        lines.append(f"Strict string matches: {correct}/{len(examples)}")
        print("\n".join(lines[:12] + lines[-1:]))
        (RESULTS / "qa_predictions.txt").write_text("\n".join(lines), encoding="utf-8")

    fit(model, tokenizer, train, val, "qa", 2, evaluate)


if __name__ == "__main__":
    main()
