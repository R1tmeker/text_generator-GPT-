from __future__ import annotations
import regex as re
from typing import Dict, List

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"
SPECIAL_TOKENS = [PAD, BOS, EOS, UNK]


class CharVocab:
    def __init__(self, tokens: List[str]):
        unique = []
        seen = set()
        for t in tokens:
            if t not in seen:
                unique.append(t)
                seen.add(t)
        self.itos: List[str] = SPECIAL_TOKENS + unique
        self.stoi: Dict[str, int] = {t: i for i, t in enumerate(self.itos)}

    @staticmethod
    def from_corpus(text: str) -> "CharVocab":
        # normalize newlines and collapse spaces
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        text = re.sub(r"\s+", " ", text)
        chars = list(text)
        return CharVocab(chars)

    def encode(self, s: str, add_bos_eos: bool = False) -> List[int]:
        ids = [self.stoi.get(ch, self.stoi[UNK]) for ch in s]
        if add_bos_eos:
            ids = [self.stoi[BOS]] + ids + [self.stoi[EOS]]
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        tokens = []
        for i in ids:
            t = self.itos[i]
            if skip_special and t in SPECIAL_TOKENS:
                continue
            tokens.append(t)
        return "".join(tokens)

    @property
    def size(self) -> int:
        return len(self.itos)
    
    def __len__(self) -> int:
        return len(self.itos)

