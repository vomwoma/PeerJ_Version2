from collections import Counter
from typing import Set

def build_vocab(file_path: str) -> Set[str]:
    """Build vocabulary from a tokenized text file."""
    vocab = set()
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            vocab.update(line.strip().split())
    return vocab


def compute_oov_ratio(eval_file: str, train_vocab: Set[str]) -> float:
    """Compute OOV ratio for eval_file given a training vocabulary."""
    total_tokens = 0
    oov_tokens = 0

    with open(eval_file, "r", encoding="utf-8") as f:
        for line in f:
            tokens = line.strip().split()
            total_tokens += len(tokens)
            oov_tokens += sum(1 for t in tokens if t not in train_vocab)

    return oov_tokens / max(total_tokens, 1)
