"""Write assets/wordpiece.json, the tokenizer Text reads with: bert-base-uncased's 30,522 WordPieces.

It is all-MiniLM-L6-v2's tokenizer.json (sentence-transformers, Apache 2.0), upgraded to the "2.0" form that
tokenizers 1.0 reads, without the truncation and padding MiniLM sets: Text reads every token of a text, and pads
nothing.

Run with tokenizers 1.0.0 installed: python scripts/wordpiece.py PATH/TO/all-MiniLM-L6-v2/tokenizer.json
"""

import pathlib
import sys

import tokenizers
from tokenizers import Tokenizer

assert tokenizers.__version__ == "1.0.0", f"tokenizers {tokenizers.__version__}: write the file with 1.0.0"
tokenizer = Tokenizer.from_file(sys.argv[1])
tokenizer.truncation = None
tokenizer.padding = None
compiled = tokenizer.compile()
assert compiled.get_vocab_size() == 30_522, f"{compiled.get_vocab_size()} tokens: give MiniLM-L6-v2's tokenizer.json"
path = pathlib.Path(__file__).parent.parent / "assets" / "wordpiece.json"
path.parent.mkdir(exist_ok=True)
path.write_text(tokenizer.to_str() + "\n")
print(f"wrote {path}: {path.stat().st_size:,} bytes, {compiled.get_vocab_size():,} tokens")
