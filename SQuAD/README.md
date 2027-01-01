# SQuAD v1.1 NLP labs

All programs share [the 10,000-row sample](data/SQuAD-v1.1-10000.csv) from the [Kaggle v1.1 CSV](https://www.kaggle.com/datasets/akashdesarda/squad-v11). This is 11.42% of 87,599 source examples. Training alone uses 9,000 examples (10.27%). Validation uses 1,000. The splits contain 354 and 88 articles respectively, with no shared titles or passages.

## Running from the repository root in PowerShell

On a fresh checkout place only `SQuAD-v1.1.csv` in `SQuAD/data`. Data, outputs, caches and weights are local. Pretrained model resources may require internet on first use.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r SQuAD/requirements.txt
python SQuAD/lab.py
python SQuAD/transformer.py
python SQuAD/text_generation.py --steps 1000
python SQuAD/tokenization.py
python SQuAD/ner_bert.py
python SQuAD/skill20_bert_ner_prep.py
python SQuAD/skill21_bert_ner.py
python SQuAD/masked_language_model.py
python SQuAD/bert_fine_tuning.py
```

The sample is already generated locally. Only run lab.py to rebuild it. It scans the original CSV, shuffles with seed 42 and keeps one question per unique passage. It preserves the first Notre Dame example for classroom demonstrations, reserving other titles for validation. It requires complete question and passage pairs up to 256 BERT tokens and exact answer boundaries. This favors shorter passages and answers aligned with WordPieces. The programs read the sample directly, building it automatically if missing. After rebuilding it rerun NER preparation and Skill 20.

## Experiments

1. **Self-attention** builds a character vocabulary from all training passages. Inspect Q, K, V, scaled scores and the triangular attention maps on one example. Standalone weights start random.
2. **Generation** visits all 9,000 training passages before repeating any, drawing 64-character windows for next-character prediction. The trained attention plot replaces the standalone plot.
3. **Tokenization** compares TikToken, SentencePiece Unigram, BERT WordPiece and GPT-2 BPE on the same sentence and reports mean lengths over all 9,000 training passages.
4. **BIO and BERT preprocessing** demonstrates question-dependent answer tags from SQuAD character offsets on the first example. Separate NER rules estimate PER, ORG and LOC tags for all 10,000 passages from naming patterns and question cues. Many names can be missed or mislabeled. These are approximate labels, not human annotations.
5. **Skill 20** aligns the NER tags to the first WordPiece per word. Special tokens, padding and continuation pieces receive -100. Padding is added when loading tensors.
6. **Skill 21** trains token classification using a lower loss weight of 0.1 for O. Word accuracy and non-O token micro F1 measure agreement with the rules, not independently verified entity recognition.
7. **Masked language modeling** masks one token in each of 10,000 passage openings (up to 64 tokens) and compares BERT's five suggestions with the original token.
8. **BERT QA** uses exact start and end positions for training, then searches for ordered answer spans of up to 30 WordPieces in each validation context.

Both CPU fine-tuning exercises update the final encoder layer and task head for two epochs. These runs can take hours. Outputs go under `results/sample_10000` and `models/sample_10000`. Files directly in the older results or model folders belong to the earlier small experiments.
