import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM
from lab import BERT, rows, RESULTS


@torch.no_grad()
def main():
    tokenizer = AutoTokenizer.from_pretrained(BERT)
    model = AutoModelForMaskedLM.from_pretrained(BERT).eval()
    torch.set_num_threads(4)
    examples = list(rows())
    hits = 0
    with (RESULTS / "masked_predictions.txt").open("w", encoding="utf-8") as out:
        for start in range(0, len(examples), 16):
            sentences = [r["context"].split(". ")[0] + "." for r in examples[start:start+16]]
            inputs = tokenizer(sentences, return_tensors="pt", padding=True, truncation=True, max_length=64)
            positions = []
            for i, ids in enumerate(inputs.input_ids):
                tokens = tokenizer.convert_ids_to_tokens(ids.tolist())
                words = [j for j in range(1, len(tokens)-1)
                         if tokens[j].isalpha() and not tokens[j+1].startswith("##")]
                positions.append(tokens.index("Catholic") if start+i == 0 else
                                 (words[len(words)//2] if words else 1))
            indices = torch.arange(len(positions))
            gold = inputs.input_ids[indices, positions].clone()
            inputs.input_ids[indices, positions] = tokenizer.mask_token_id
            # Project just the masked positions into the vocabulary.
            hidden = model.bert(**inputs).last_hidden_state[indices, positions]
            scores, ids = model.cls(hidden).softmax(-1).topk(5)
            hits += (ids == gold[:, None]).any(1).sum().item()
            for i, sentence in enumerate(sentences):
                masked = tokenizer.decode(inputs.input_ids[i], skip_special_tokens=False).split("[SEP]")[0]
                guesses = list(zip(tokenizer.convert_ids_to_tokens(ids[i].tolist()), scores[i].tolist()))
                line = f"{start+i} {masked} | original {tokenizer.convert_ids_to_tokens(gold[i].item())} | {guesses}"
                print(line, file=out)
                if start+i == 0:
                    print(line)
    print("Top-five matches:", hits, "/", len(examples))


if __name__ == "__main__":
    main()
