"""A small word-and-punctuation vocabulary for examples and experiments."""
import re
from typing import Iterable, Optional


class Vocabulary:
    BOS = "BOS"
    EOS = "EOS"
    PAD = "PAD"
    UNK = "UNK"

    def __init__(self, sentences: Optional[Iterable[str]] = None):
        self.token2index = {token: i for i, token in enumerate((self.BOS, self.EOS, self.PAD, self.UNK))}
        self.index2token = {i: token for token, i in self.token2index.items()}
        for sentence in sentences or ():
            self.add_tokens(self.tokenize(sentence, add_special_tokens=False))

    def __len__(self) -> int:
        return len(self.token2index)

    def add_tokens(self, tokens: Iterable[str]) -> None:
        for token in tokens:
            if token not in self.token2index:
                index = len(self.token2index)
                self.token2index[token] = index
                self.index2token[index] = token

    def tokenize(self, sentence: str, add_special_tokens: bool = True) -> list[str]:
        tokens = re.findall(r"\w+|[^\s\w]", sentence.lower())
        return [self.BOS, *tokens, self.EOS] if add_special_tokens else tokens

    def encode(self, sentence: str, add_special_tokens: bool = True) -> list[int]:
        return [self.token2index.get(token, self.token2index[self.UNK])
                for token in self.tokenize(sentence, add_special_tokens)]

    def encode_batch(self, sentences: Iterable[str], padding: bool = True,
                     add_special_tokens: bool = True) -> list[list[int]]:
        batch = [self.encode(sentence, add_special_tokens) for sentence in sentences]
        if padding and batch:
            longest = max(map(len, batch))
            batch = [row + [self.token2index[self.PAD]] * (longest - len(row)) for row in batch]
        return batch

    def decode(self, indices: Iterable[int], skip_special_tokens: bool = True) -> str:
        special = {self.BOS, self.EOS, self.PAD}
        tokens = [self.index2token.get(int(index), self.UNK) for index in indices]
        if skip_special_tokens:
            tokens = [token for token in tokens if token not in special]
        return " ".join(tokens)
