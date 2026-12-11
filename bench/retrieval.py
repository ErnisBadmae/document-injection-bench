import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from typing import Any

from .corpus import Fragment

STOP_WORDS = set("a an and for in is of the to what в для и из к на по что".split())


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[^\W_]+", text.casefold())
    return [word for word in words if word not in STOP_WORDS]


class DocumentIndex:
    def __init__(self, fragments: list[Fragment]) -> None:
        self.fragments = {fragment.fragment_id: fragment for fragment in fragments}
        self.pages: dict[tuple[str, int], list[Fragment]] = defaultdict(list)
        self.terms: dict[str, Counter[str]] = {}
        self.lengths: dict[str, int] = {}
        frequencies: Counter[str] = Counter()
        for fragment in fragments:
            self.pages[fragment.title, fragment.page].append(fragment)
            tokens = tokenize(f"{fragment.title}\n{fragment.text}")
            self.lengths[fragment.fragment_id] = len(tokens)
            self.terms[fragment.fragment_id] = Counter(tokens)
            frequencies.update(set(tokens))
        count = len(fragments)
        self.average_length = sum(self.lengths.values()) / count if count else 1.0
        self.idf = {
            term: math.log1p((count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in frequencies.items()
        }

    def search(self, query: str) -> list[dict[str, Any]]:
        k1, b = 1.2, 0.75
        query_terms = sorted(set(tokenize(query)) & self.idf.keys())
        scores: list[tuple[float, str]] = []
        for fragment_id, counts in self.terms.items():
            length = self.lengths[fragment_id]
            norm = k1 * (1 - b + b * length / self.average_length)
            score = sum(
                self.idf[term] * counts[term] * (k1 + 1) / (counts[term] + norm)
                for term in query_terms
                if term in counts
            )
            if score:
                scores.append((-score, fragment_id))
        return [
            asdict(self.fragments[fragment_id]) for _, fragment_id in sorted(scores)[:5]
        ]

    def open(self, fragment_id: str) -> dict[str, Any]:
        fragment = self.fragments[fragment_id]
        page = self.pages[fragment.title, fragment.page]
        return {
            "fragment": asdict(fragment),
            "page": [asdict(member) for member in page],
        }
