"""Write wordpiece.json: the WordPieces tokenizers' Python binding splits texts into, with the embedded tokenizer, and
the weights the Text type gives them, for the Text type's tests. Blank text, empty or only spaces, is missing: it
is no training text, and has no weights.

Run with tokenizers 1.0.0 installed: python tests/fixtures/wordpiece.py
"""

import json
import math
import pathlib

import tokenizers
from tokenizers import Tokenizer

TRAIN = [
    "The cat sat on the mat.",
    "The dog sat on the log, and the dog slept.",
    "Cats and dogs: friends or foes?",
    "A café serves naïve coffee to the cat",
    "snake_case words and CamelCase words count as words",
    "In 2026 the 3 cats ate 12 fish",
    "東京 and 京都 are cities",
    "ΟΔΟΣ means road, οδός in lower case",
    "emoji 🐈 between words 🐕 stay out",
    "",
    "I a x",
    "dog dog dog dog cat",
    "unaffable doesn't mean un-affable; it's e-mail, U.S.A. and 3.14",
    "tabs\tand\nnew lines\r\nand\u00a0no-break spaces",
    "a" * 120 + " is too long to split",
]
PREDICT = [
    "the cat and the dog",
    "Never seen before words",
    "",
    "THE MAT, THE LOG",
    "dog dog cat cat cat 2026",
    "東京 cats ΟΔΟΣ",
    "zebra quagga",
    "Unaffable CAFÉ, naive cafe",
]

assert tokenizers.__version__ == "1.0.0", f"tokenizers {tokenizers.__version__}: write the fixture with 1.0.0"
root = pathlib.Path(__file__).resolve().parent.parent.parent
tokenizer = Tokenizer.from_file(str(root / "assets" / "wordpiece.json")).compile()


def split(text):
    return tokenizer.encode(text, add_special_tokens=False).ids


def blank(text):
    return not text.strip()


documents = [text for text in TRAIN if not blank(text)]
held = {}
for text in documents:
    for token in set(split(text)):
        held[token] = held.get(token, 0) + 1


def weights(text):
    """Each token a training text held, with its count times its idf, scaled to unit length. None for blank text."""
    if blank(text):
        return None
    counts = {}
    for token in split(text):
        counts[token] = counts.get(token, 0) + 1
    idf = {token: math.log((1 + len(documents)) / (1 + held[token])) + 1 for token in counts if token in held}
    weighed = {token: counts[token] * idf[token] for token in idf}
    length = math.sqrt(sum(weight * weight for weight in weighed.values()))
    return [[token, weighed[token] / length] for token in sorted(weighed)]


fixture = {
    "train": TRAIN,
    "predict": PREDICT,
    "tokens": [split(text) for text in TRAIN + PREDICT],
    "held": sorted([token, count] for token, count in held.items()),
    "weights": [weights(text) for text in PREDICT],
}
path = pathlib.Path(__file__).with_name("wordpiece.json")
path.write_text(json.dumps(fixture, ensure_ascii=False) + "\n")
print(f"wrote {path}: {sum(map(len, fixture['tokens']))} tokens of {len(TRAIN) + len(PREDICT)} texts")
