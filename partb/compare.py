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

    corpus = corpus_path.read_text(encoding="utf-8")

    # Part A tokenizer
    spec = load_spec(spec_path)
    dfa = build_token_dfa(spec)
    lexer_tokens = scan(dfa, spec, corpus)
    unique_lexemes = sorted({t.lexeme for t in lexer_tokens}, key=len, reverse=True)

    # OpenAI tiktoken
    encoding = tiktoken.get_encoding("cl100k_base")
    bpe_tokens = encoding.encode(corpus)

    # Compare how the longest lexemes from your corpus are split by tiktoken
    longest_comparisons = []
    for lex in unique_lexemes[:10]:
        bpe_ids = encoding.encode(lex)
        bpe_pieces = [encoding.decode([tid]) for tid in bpe_ids]
        longest_comparisons.append(
            f"  {lex!r} -> MiniTok: 1 token | Tiktoken ({len(bpe_pieces)}): {bpe_pieces}"
        )

    results = f"""PART B: TOKENIZER COMPARISON
============================
Corpus size: {len(corpus)} chars | {len(corpus.encode('utf-8'))} bytes

MINITOK (Part A)
----------------
Token classes in spec: {len(spec.tokens)}
Unique lexemes in corpus: {len(unique_lexemes)}
Total tokens emitted: {len(lexer_tokens)}

TIKTOKEN (cl100k_base)
----------------------
Fixed vocabulary size: {encoding.n_vocab}
Total tokens emitted: {len(bpe_tokens)}

LONGEST LEXEMES IN CORPUS (MiniTok vs Tiktoken)
-----------------------------------------------
{chr(10).join(longest_comparisons)}
"""

    output_path = partb / "comparison_results.txt"
    output_path.write_text(results, encoding="utf-8")
    print(results)


if __name__ == "__main__":
    main()
