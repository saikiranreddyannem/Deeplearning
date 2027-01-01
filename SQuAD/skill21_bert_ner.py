import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer
from skill20_bert_ner_prep import load_data, TAGS
from training import fit
from lab import BERT, RESULTS


def evaluate(model, tokenizer, val):
    correct = total = hits = predicted = actual = 0
    lines = ["WordPiece\tRule tag\tPredicted"]
    for item in val:
        predictions = model(input_ids=item["input_ids"][None],
                            attention_mask=item["attention_mask"][None]).logits[0].argmax(-1)
        tokens = tokenizer.convert_ids_to_tokens(item["input_ids"].tolist())
        for token, gold, guess in zip(tokens, item["labels"].tolist(), predictions.tolist()):
            if gold == -100:
                continue
            total += 1
            correct += gold == guess
            hits += gold == guess and gold != 0
            predicted += guess != 0
            actual += gold != 0
            lines.append(f"{token}\t{TAGS[gold]}\t{TAGS[guess]}")
    lines.append(f"Word accuracy {correct/total:.3f}, non-O token micro F1 {2*hits/(actual+predicted):.3f}")
    print("\n".join(lines[:20] + lines[-1:]))
    (RESULTS / "ner_predictions.txt").write_text("\n".join(lines), encoding="utf-8")


def main():
    torch.manual_seed(42)
    torch.set_num_threads(3)
    train, val = load_data()
    tokenizer = AutoTokenizer.from_pretrained(BERT)
    model = AutoModelForTokenClassification.from_pretrained(
        BERT, num_labels=len(TAGS), id2label=dict(enumerate(TAGS)),
        label2id={name: i for i, name in enumerate(TAGS)})
    fit(model, tokenizer, train, val, "ner", 2, evaluate)


if __name__ == "__main__":
    main()
