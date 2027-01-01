import os
import sentencepiece as spm
import tiktoken
from transformers import AutoTokenizer
from lab import ROOT, RESULTS, BERT, sample, passages


def main():
    text = sample()
    print("Original:", text)
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / "cache"))
    enc = tiktoken.get_encoding("cl100k_base")
    ids = enc.encode(text)
    print("TikToken", len(ids), [enc.decode([i]) for i in ids], ids)

    prefix = str(RESULTS / "unigram")
    corpus = list(passages())
    spm.SentencePieceTrainer.train(sentence_iterator=iter(corpus), model_prefix=prefix,
                                   vocab_size=4096, max_sentence_length=16384,
                                   character_coverage=0.9995, hard_vocab_limit=False)
    sp = spm.SentencePieceProcessor(model_file=prefix + ".model")
    print("SentencePiece", len(sp.encode(text)), sp.encode_as_pieces(text), sp.encode(text))
    print("Mean tokens per passage over", len(corpus), "training passages")
    print("TikToken", sum(len(enc.encode(s)) for s in corpus) / len(corpus))
    print("SentencePiece", sum(len(sp.encode(s)) for s in corpus) / len(corpus))

    for name, checkpoint in [("WordPiece", BERT), ("Byte-level BPE", "gpt2")]:
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        ids = tokenizer.encode(text, add_special_tokens=False)
        print(name, len(ids), tokenizer.convert_ids_to_tokens(ids), ids)
        print(name, sum(len(tokenizer.encode(s, add_special_tokens=False))
                        for s in corpus) / len(corpus))


if __name__ == "__main__":
    main()
