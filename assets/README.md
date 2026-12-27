# Assets

Files the package embeds when it is built.

## wordpiece.json

The tokenizer `rf.Text` reads with: bert-base-uncased's vocabulary of 30,522 WordPieces, with its normalizer (lower
case, accents stripped) and pre-tokenizer (split at spaces and punctuation).

- **Source.** `tokenizer.json` of
  [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), revision
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. It holds the vocabulary of Google's
  [bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased).
- **Licence.** Apache License 2.0, as for both models and this crate.
- **Changes.** Upgraded to the "2.0" form that `tokenizers` 1.0 reads, and without the truncation and padding at 128
  tokens that MiniLM's file sets. `scripts/wordpiece.py` writes it, with `tokenizers` 1.0.0.
