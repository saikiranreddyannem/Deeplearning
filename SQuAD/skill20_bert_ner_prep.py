import csv
from itertools import groupby
import torch
from transformers import AutoTokenizer
from ner_bert import FILE, prepare
from lab import RESULTS, BERT, TRAIN, VALID, LENGTH

TAGS = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC", "B-ORG", "I-ORG"]
PREPARED = RESULTS / "ner_prepared.csv"


def create_csv():
    if not FILE.exists():
        prepare()
    tokenizer = AutoTokenizer.from_pretrained(BERT)
    temporary = PREPARED.with_suffix(".tmp")
    with FILE.open(encoding="utf-8") as source, temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["row", "split", "token", "input_ids", "attention_mask", "labels"])
        for index, records in groupby(csv.DictReader(source), key=lambda r: r["row"]):
            example = list(records)
            words = [r["word"] for r in example]
            encoded = tokenizer(words, is_split_into_words=True, truncation=True, max_length=LENGTH)
            previous = None
            for token, word_id, token_id in zip(encoded.tokens(), encoded.word_ids(), encoded.input_ids):
                target = -100 if word_id is None or word_id == previous else TAGS.index(example[word_id]["tag"])
                previous = word_id
                writer.writerow([index, example[0]["split"], token, token_id, 1, target])
                if index == "0":
                    print(token, token_id, TAGS[target] if target >= 0 else "ignored")
    temporary.replace(PREPARED)


def load_data():
    if not PREPARED.exists() or (FILE.exists() and FILE.stat().st_mtime > PREPARED.stat().st_mtime):
        create_csv()
    train, val = [], []
    with PREPARED.open(encoding="utf-8") as file:
        for _, records in groupby(csv.DictReader(file), key=lambda r: r["row"]):
            group = list(records)
            item = {}
            for key, pad in (("input_ids", 0), ("attention_mask", 0), ("labels", -100)):
                values = [int(record[key]) for record in group]
                item[key] = torch.tensor(values + [pad] * (LENGTH - len(values)))
            (train if group[0]["split"] == "train" else val).append(item)
    if (len(train), len(val)) != (TRAIN, VALID):
        raise ValueError("Incomplete labels. Rerun ner_bert.py and Skill 20.")
    return train, val


if __name__ == "__main__":
    create_csv()
    train, val = load_data()
    print("Training and validation passages:", len(train), len(val))
    print("Tensor shapes:", {k: v.shape for k, v in train[0].items()})
