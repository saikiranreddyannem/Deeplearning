"""Generate approximate BIO tags from the sampled passages, without another corpus."""
import re
import csv
from transformers import AutoTokenizer
from lab import rows, RESULTS, BERT

# These rules are weak supervision. They miss names and can misclassify them.
NAME = r"[A-Z][\w’'-]+(?: (?:[A-Z][\w’'-]+|[A-Z]\.)){0,3}"
RULES = [
    ("ORG", re.compile(rf"\b({NAME} (?:University|College|Company|Corporation|Association|Institute|Bank|Council|Party|Club))\b")),
    ("ORG", re.compile(rf"\b((?:University|College|Bank|Institute) of {NAME})\b")),
    ("PER", re.compile(rf"\b(?:President|Professor|King|Queen|Dr\.|Sir|Mr\.|Mrs\.|General|Pope) ({NAME})\b")),
    ("LOC", re.compile(rf"\b(?:in|near|from|located in|city of|state of|province of) ({NAME})\b")),
]
FILE = RESULTS / "ner_words.csv"


def entity_spans(row):
    text = row["context"]
    spans = []

    def add(start, end, kind):
        if not any(start < b and a < end for a, b, _ in spans):
            spans.append((start, end, kind))

    for kind, pattern in RULES:
        for match in pattern.finditer(text):
            add(*match.span(1), kind)
    # Only use short name-like answers with an explicit question cue.
    question = row["question"].lower()
    if re.fullmatch(NAME, row["answer"]):
        for prefix, kind in [("who ", "PER"), ("where ", "LOC"), ("which city ", "LOC"),
                             ("what country ", "LOC"), ("which company ", "ORG")]:
            if question.startswith(prefix):
                add(int(row["answer_start"]), int(row["answer_end"]), kind)
                break
    return sorted(spans)


def prepare():
    with FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["row", "split", "word", "tag"])
        for i, row in enumerate(rows()):
            spans = entity_spans(row)
            for match in re.finditer(r"\w+|[^\w\s]", row["context"]):
                label = "O"
                for start, end, kind in spans:
                    if start <= match.start() < end:
                        label = ("B-" if match.start() == start else "I-") + kind
                        break
                writer.writerow([i, row["split"], match.group(), label])
                if i < 3 and label != "O":
                    print(i, match.group(), label)


def show_answer():
    row = next(rows())
    start, end = int(row["answer_start"]), int(row["answer_end"])
    print("Question:", row["question"], "Answer:", row["answer"])
    tokenizer = AutoTokenizer.from_pretrained(BERT)
    inputs = tokenizer(row["question"], row["context"], return_offsets_mapping=True,
                       padding="max_length", max_length=256, return_tensors="pt")
    for name in ["input_ids", "attention_mask", "token_type_ids"]:
        print(name, inputs[name].shape, inputs[name][0].tolist())
    import matplotlib.pyplot as plt
    from collections import Counter
    with FILE.open(encoding="utf-8") as file:
        counts = Counter(row["tag"] for row in csv.DictReader(file))
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), layout="constrained")
    axes[0].bar(list(counts), list(counts.values()))
    axes[0].set_title("Rule-based NER labels across 10,000 passages")
    axes[1].imshow(inputs.attention_mask, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    axes[1].set(yticks=[], xlabel="WordPiece position", title="Question and context mask (blue = attended, white = padding)")
    fig.savefig(RESULTS / "preprocessing.png")
    plt.close(fig)
    first = True
    for token, segment, (a, b) in zip(inputs.tokens(), inputs.sequence_ids(),
                                      inputs.offset_mapping[0].tolist()):
        if segment != 1:
            continue
        if a < end and b > start:
            print(token, "B-ANS" if first else "I-ANS")
            first = False
        else:
            print(token, "O")


if __name__ == "__main__":
    prepare()
    show_answer()
