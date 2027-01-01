"""SQuAD classroom views. Keep heavy model imports out of the image dashboard."""
import os
import re
import sys
import threading
import subprocess
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from flask import Blueprint, abort, current_app, render_template, request, redirect, url_for

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from SQuAD import lab

nlp = Blueprint("nlp", __name__, url_prefix="/nlp")
TASKS = {"explore": "Dataset Exploration", "generate": "Text Generation",
         "tokens": "Tokenization", "bio": "BIO Tagging", "ner": "BERT NER"}
NER = "dslim/bert-base-NER"
CHECKPOINT = lab.RESULTS / "decoder.pt"
LOCK = threading.Lock()
training = None


@nlp.app_context_processor
def menu():
    return {"nlp_tasks": TASKS}


@lru_cache(maxsize=1)
def dataset():
    data = list(lab.rows())
    titles = defaultdict(list)
    for i, row in enumerate(data):
        titles[row["title"]].append(i)
    counts = Counter(r["question"].lower().split()[0] for r in data)
    stats = [(name, f"{count:,}") for name, count in [
        ("Passages", len(data)), ("Articles", len(titles)),
        ("Training", lab.TRAIN), ("Validation", lab.VALID)]]
    return data, dict(sorted(titles.items())), counts.most_common(7), stats


def sentence_ranges(text, start, end):
    # Do not break inside the annotated answer or after common abbreviations.
    cuts = [0]
    for match in re.finditer(r'(?<=[.!?])\s+(?=[A-Z0-9“"])', text):
        if start < match.end() < end or re.search(r'\b(?:Mr|Mrs|Dr|Prof|St|[A-Z])\.$', text[:match.start()]):
            continue
        cuts.append(match.end())
    return list(zip(cuts, cuts[1:] + [len(text)]))


def tagged(text, start, end):
    tokens = []
    for m in re.finditer(r"\w+|[^\w\s]", text):
        edges = [m.start()] + [x for x in (start, end) if m.start() < x < m.end()] + [m.end()]
        for a, b in zip(edges, edges[1:]):
            label = "B-ANS" if a == start else "I-ANS" if start < a < end else "O"
            tokens.append((text[a:b], label))
    return tokens


def pretrained(factory, name):
    try:
        return factory.from_pretrained(name, local_files_only=True)
    except OSError:
        return factory.from_pretrained(name)


@lru_cache(maxsize=1)
def tokenizers():
    import tiktoken
    import sentencepiece as sp
    from transformers import AutoTokenizer
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(lab.ROOT / "cache"))
    model = lab.RESULTS / "unigram.model"
    if not model.exists():
        sp.SentencePieceTrainer.train(sentence_iterator=lab.passages(), model_prefix=str(model.with_suffix("")),
                                      vocab_size=4096, max_sentence_length=16384, character_coverage=0.9995,
                                      hard_vocab_limit=False)
    return (tiktoken.get_encoding("cl100k_base"), sp.SentencePieceProcessor(model_file=str(model)),
            pretrained(AutoTokenizer, lab.BERT), pretrained(AutoTokenizer, "gpt2"))


def tokenize(text):
    tik, sp, bert, gpt = tokenizers()
    ids = tik.encode_ordinary(text)
    result = {"TikToken": [(repr(tik.decode_single_token_bytes(i))[2:-1], i) for i in ids],
              "SentencePiece": list(zip(sp.encode_as_pieces(text), sp.encode(text)))}
    for name, encoder in [("BERT WordPiece", bert), ("GPT-2 BPE", gpt)]:
        ids = encoder.encode(text, add_special_tokens=False)
        result[name] = list(zip(encoder.convert_ids_to_tokens(ids), ids))
    return result


@lru_cache(maxsize=1)
def recognizer():
    from transformers import AutoTokenizer, AutoModelForTokenClassification
    return pretrained(AutoTokenizer, NER), pretrained(AutoModelForTokenClassification, NER).eval()


def entities(text):
    import torch
    tokenizer, model = recognizer()
    inputs = tokenizer(text, return_offsets_mapping=True, return_tensors="pt")
    offsets = inputs.pop("offset_mapping")[0].tolist()
    with torch.inference_mode():
        confidence, labels = model(**inputs).logits[0].softmax(-1).max(-1)
    spans = []
    for (a, b), label, score in zip(offsets, labels.tolist(), confidence.tolist()):
        tag = model.config.id2label[label]
        if tag == "O" or b <= a:
            continue
        prefix, kind = tag.split("-", 1)
        if (spans and spans[-1][2] == kind and not text[spans[-1][1]:a].strip()
                and (prefix == "I" or spans[-1][1] == a)):
            spans[-1][1] = b
            spans[-1][3].append(score)
        else:
            spans.append([a, b, kind, [score]])
    return [(a, b, kind, round(100 * sum(scores) / len(scores), 1)) for a, b, kind, scores in spans]


@lru_cache(maxsize=1)
def decoder(version):
    import torch
    from SQuAD.transformer import Transformer
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = Transformer(len(state["vocab"]))
    model.load_state_dict(state.pop("weights"))
    return model.eval(), state


def generate(prompt, temperature, length):
    import torch
    from SQuAD.transformer import BLOCK
    model, state = decoder(CHECKPOINT.stat().st_mtime_ns)
    vocab = state["vocab"]
    lookup = {c: i for i, c in enumerate(vocab)}
    ids = torch.tensor([[lookup.get(c, lookup[" "]) for c in prompt[-BLOCK:]]])
    output = []
    with torch.inference_mode():
        for _ in range(length):
            logits = model(ids[:, -BLOCK:])[:, -1]
            token = torch.multinomial((logits / temperature).softmax(-1), 1)
            ids = torch.cat([ids, token], dim=1)
            output.append(vocab[token.item()])
    return "".join(output), state["steps"]


@nlp.post("/train")
def train():
    global training
    if request.headers.get("Sec-Fetch-Site") == "cross-site":
        abort(403)
    with LOCK:
        if training is None or training.poll() is not None:
            with (lab.RESULTS / "web_training.log").open("w") as log:
                training = subprocess.Popen(
                    [sys.executable, "-u", str(lab.ROOT / "text_generation.py"), "--steps", "3000"],
                    stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "MPLBACKEND": "Agg"},
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return redirect(url_for("nlp.page", task="generate", row=request.form.get("row", type=int)))


@nlp.get("/")
def home():
    return redirect(url_for("nlp.page", task="explore"))


@nlp.route("/<task>", methods=["GET", "POST"])
def page(task):
    if task not in TASKS:
        abort(404)
    data, titles, counts, stats = dataset()
    index = request.args.get("row", 0, type=int)
    if not 0 <= index < len(data):
        abort(404)
    row = data[index]
    text = row["context"]
    start, end = int(row["answer_start"]), int(row["answer_end"])
    ranges = sentence_ranges(text, start, end)
    answer_index = next(i for i, (a, b) in enumerate(ranges) if a <= start < b)
    number = request.args.get("sentence", answer_index, type=int)
    if not 0 <= number < len(ranges):
        abort(404)
    a, b = ranges[number]
    sentence = text[a:b].rstrip()
    options = [(n, data[n]["question"]) for n in titles[row["title"]]]
    result = {}
    try:
        if task == "bio":
            result["tags"] = tagged(sentence, start-a, end-a)
        elif task == "tokens":
            result["methods"] = tokenize(sentence)
        elif task == "ner":
            result["spans"] = entities(sentence)
        elif task == "generate":
            prompt = request.form.get("prompt", sentence).strip()[:500]
            length = request.form.get("length", 120, type=int)
            temp = request.form.get("temperature", 0.8, type=float)
            if not prompt or length not in (60, 120, 240) or not 0.2 <= temp <= 1.5:
                abort(400)
            status = training.poll() if training is not None else None
            result.update(prompt=prompt, length=length, temp=temp, ready=CHECKPOINT.exists(),
                          running=training is not None and status is None, failed=bool(status))
            if request.method == "POST" and CHECKPOINT.exists():
                result["completion"], result["steps"] = generate(prompt, temp, length)
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        current_app.logger.exception("NLP task failed")
        result["error"] = f"Could not load {TASKS[task]}. Check the model cache and connection. {type(exc).__name__}"
    return render_template("nlp.html", task=task, selected=index, item=row, titles=titles, options=options,
                           counts=counts, stats=stats, total=len(data), start=start, end=end,
                           sentences=[text[i:j].strip() for i, j in ranges], number=number,
                           sentence=sentence, answer_index=answer_index, **result)
