"""
Query processing.

Turns a raw user query into Lexicon term IDs that the Searcher can look up.

Pipeline:
    raw query -> tokenize_text() -> Lexicon lookup -> ProcessedQuery

Notes:
    * Stop words are NOT removed. The project spec requires that a query like
      "Data structures and Algorithms" matches documents containing all four
      words, including "and".
    * Terms missing from the Lexicon are ignored (and reported separately).
    * Repeated query terms are collapsed, keeping first-seen order.
"""

from dataclasses import dataclass, field
from typing import List

from src.tokenizer import tokenize_text


@dataclass
class ProcessedQuery:
    original: str
    tokens: List[str] = field(default_factory=list)         # all normalized tokens
    term_ids: List[int] = field(default_factory=list)       # unique known term IDs
    unknown_terms: List[str] = field(default_factory=list)  # tokens not in Lexicon

    @property
    def is_empty(self):
        """True when no query term exists in the Lexicon."""
        return not self.term_ids


class QueryProcessor:

    def __init__(self, lexicon):
        # Any object exposing get_term_id(term) -> int | None (our Lexicon)
        self.lexicon = lexicon

    def process(self, query):
        """
        Normalizes a query and maps its tokens to Lexicon term IDs.
        """

        tokens = tokenize_text(query)

        term_ids = []
        unknown_terms = []
        seen_ids = set()

        for token in tokens:

            term_id = self.lexicon.get_term_id(token)

            if term_id is None:
                if token not in unknown_terms:
                    unknown_terms.append(token)
                continue

            if term_id not in seen_ids:
                seen_ids.add(term_id)
                term_ids.append(term_id)

        return ProcessedQuery(
            original=query if isinstance(query, str) else "",
            tokens=tokens,
            term_ids=term_ids,
            unknown_terms=unknown_terms,
        )
