import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "SQuAD-v1.1.csv"
CSV = ROOT / "data" / "SQuAD-v1.1-10000.csv"
RESULTS = ROOT / "results" / "sample_10000"
RESULTS.mkdir(parents=True, exist_ok=True)
BERT = "bert-base-cased"
TRAIN, VALID = 9000, 1000
LENGTH = 256


def create_sample():
    """Scan the source once. Select one example per paragraph, split by article."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BERT)
    rng = random.Random(42)
    with SOURCE.open(encoding="utf-8", newline="") as file:
        data = list(csv.DictReader(file))
    first = data[0]
    titles = sorted({r["title"] for r in data} - {first["title"]})
    held_out = set(rng.sample(titles, len(titles) // 5))
    rng.shuffle(data)
    data.insert(0, first)  # Keep the original classroom example.
    selected = {"train": [], "validation": []}
    seen = set()
    for row in data:
        text = row["context"]
        split = "validation" if row["title"] in held_out else "train"
        target = VALID if split == "validation" else TRAIN
        if text in seen or len(selected[split]) >= target:
            continue
        # Keep complete BERT inputs with exact WordPiece answer boundaries.
        enc = tokenizer(row["question"], text, return_offsets_mapping=True)
        if len(enc.input_ids) > LENGTH:
            continue
        offsets = [pair for pair, segment in zip(enc.offset_mapping, enc.sequence_ids()) if segment == 1]
        start, end = int(row["answer_start"]), int(row["answer_end"])
        if not any(a == start for a, b in offsets) or not any(b == end for a, b in offsets):
            continue
        selected[split].append(dict(row, split=split))
        seen.add(text)
        if len(seen) == TRAIN + VALID:
            break
    if len(seen) != TRAIN + VALID:
        raise ValueError("Insufficient distinct eligible SQuAD paragraphs")
    with CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[*first, "split"])
        writer.writeheader()
        for group in selected.values():
            writer.writerows(group)


def rows(split=None):
    if not CSV.exists():
        create_sample()
    with CSV.open(encoding="utf-8", newline="") as file:
        data = list(csv.DictReader(file))
    training = [r for r in data if r["split"] == "train"]
    validation = [r for r in data if r["split"] == "validation"]
    if (len(training) != TRAIN or len(validation) != VALID or len(data) != TRAIN + VALID
            or len({r["context"] for r in data}) != len(data)
            or {r["title"] for r in training} & {r["title"] for r in validation}):
        raise ValueError("Invalid sample. Run python lab.py to rebuild it.")
    for row in data:
        start, end = int(row["answer_start"]), int(row["answer_end"])
        if row["context"][start:end] != row["answer"]:
            raise ValueError("Invalid answer offsets in SQuAD CSV")
        if split is None or row["split"] == split:
            yield row


def passages():
    for row in rows("train"):
        yield row["context"]


def sample():
    return next(rows())["context"].split(". ")[0] + "."


if __name__ == "__main__":
    create_sample()
    print(CSV, sum(1 for _ in rows()), "validated rows")
