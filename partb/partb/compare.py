
from pathlib import Path
import sys

# Add project root to Python path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tiktoken
from minitok.spec import load_spec
from minitok.automata import build_token_dfa, scan


def main():
    partb = Path(__file__).resolve().parent

    corpus_path = partb / "corpus.txt"
    spec_path = partb / "tokens_partb.json"

    # Read corpus
    corpus = corpus_path.read_text(encoding="utf-8")

    # Part A tokenizer
    spec = load_spec(spec_path)
    dfa = build_token_dfa(spec)
    lexer_tokens = scan(dfa, spec, corpus)

    # OpenAI tiktoken
    encoding = tiktoken.get_encoding("cl100k_base")
    bpe_tokens = encoding.encode(corpus)

    # Results
    lexer_count = len(lexer_tokens)
    bpe_count = len(bpe_tokens)

    results = f"""
PART B: TOKENIZER COMPARISON
============================

Corpus size:
Characters: {len(corpus)}
Bytes: {len(corpus.encode('utf-8'))}

MINITOK RESULTS
---------------
Vocabulary classes: {len(spec.tokens)}
Number of tokens: {lexer_count}

TIKTOKEN RESULTS
----------------
Encoding: cl100k_base
Vocabulary size: {encoding.n_vocab}
Number of tokens: {bpe_count}

COMPARISON
----------
MinITok tokens: {lexer_count}
Tiktoken tokens: {bpe_count}
Difference: {abs(lexer_count - bpe_count)}

MINITOK SAMPLE
--------------
{[t.lexeme for t in lexer_tokens[:40]]}

TIKTOKEN SAMPLE
---------------
{bpe_tokens[:40]}

"""

    output_path = partb / "comparison_results.txt"
    output_path.write_text(results, encoding="utf-8")

    print(results)
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
