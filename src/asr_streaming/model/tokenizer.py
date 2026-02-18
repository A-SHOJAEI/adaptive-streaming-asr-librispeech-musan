from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CharTokenizer:
    blank_token: str = "<blank>"

    def __post_init__(self) -> None:
        symbols = [self.blank_token, " ", "'", *[chr(c) for c in range(ord("A"), ord("Z") + 1)]]
        self.id_to_token = symbols
        self.token_to_id = {token: idx for idx, token in enumerate(symbols)}
        self.blank_id = 0

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def normalize(self, text: str) -> str:
        text = text.upper().strip()
        allowed = set(self.token_to_id.keys())
        normalized = "".join(ch if ch in allowed else " " for ch in text)
        return " ".join(normalized.split())

    def encode(self, text: str) -> list[int]:
        normalized = self.normalize(text)
        return [self.token_to_id[ch] for ch in normalized]

    def decode_ctc(self, token_ids: list[int]) -> str:
        decoded: list[str] = []
        prev = None
        for token_id in token_ids:
            if token_id == self.blank_id:
                prev = token_id
                continue
            if prev == token_id:
                continue
            decoded.append(self.id_to_token[token_id])
            prev = token_id
        return "".join(decoded).strip()
