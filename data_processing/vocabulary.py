import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable


SPECIAL_TOKENS = ("<pad>", "<start>", "<end>", "<unk>")


def tokenize(caption: str) -> list[str]:
    """Lowercase the caption and split it into words and punctuation."""
    return re.findall(r"\w+(?:['’]\w+)*|[^\w\s]", caption.lower())


class Vocabulary:
    def __init__(self, word_to_id: dict[str, int]):
        self.word_to_id = word_to_id
        self.id_to_word = {idx: word for word, idx in word_to_id.items()}
        self.pad_id = word_to_id["<pad>"]
        self.start_id = word_to_id["<start>"]
        self.end_id = word_to_id["<end>"]
        self.unk_id = word_to_id["<unk>"]

    def __len__(self) -> int:
        return len(self.word_to_id)

    @classmethod
    def build(cls, captions: Iterable[str], min_freq: int = 2) -> "Vocabulary":
        counts = Counter(word for caption in captions for word in tokenize(caption))
        word_to_id = {word: idx for idx, word in enumerate(SPECIAL_TOKENS)}

        for word in sorted(counts):
            if counts[word] >= min_freq:
                word_to_id[word] = len(word_to_id)

        return cls(word_to_id)

    def encode(self, caption: str) -> list[int]:
        word_ids = [
            self.word_to_id.get(word, self.unk_id)
            for word in tokenize(caption)
        ]
        return [self.start_id, *word_ids, self.end_id]

    def decode(self, token_ids: Iterable[int]) -> str:
        words = []
        for token_id in token_ids:
            token_id = int(token_id)
            if token_id == self.end_id:
                break
            if token_id in (self.pad_id, self.start_id):
                continue
            words.append(self.id_to_word.get(token_id, "<unk>"))

        return " ".join(words)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.word_to_id, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        word_to_id = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(word_to_id)