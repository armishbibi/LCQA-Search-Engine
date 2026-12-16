"""
Search over the barrel-based Inverted Index.

Postings come back as NumPy arrays (TermPostings) read from memory-mapped
barrels, so even a word found in every document (e.g. "allah") costs a few
milliseconds. Documents added after the index was built live in a small
DeltaIndex that is merged in at query time; the barrels on disk never change
until the next full build.

Only the barrels that hold the query's terms are opened. Terms are visited in
barrel order so each barrel is opened once per query.
"""

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from src.postings import FIELDS, TermPostings

MATCH_ALL = "all"   # document must contain every query term (AND)
MATCH_ANY = "any"   # document must contain at least one query term (OR)


@dataclass
class SearchResult:
    # doc_id -> term_id -> field_name -> positions   (matching documents only)
    matches: Dict[int, Dict[int, Dict[str, List[int]]]] = field(default_factory=dict)

    # term_id -> number of documents in the whole index containing the term.
    # Kept separate from `matches` because AND-filtering shrinks the matches,
    # but IDF must be computed from the full posting lists.
    doc_freqs: Dict[int, int] = field(default_factory=dict)

    @property
    def doc_ids(self):
        return list(self.matches.keys())


class DeltaIndex:
    """
    Postings of documents added after the last full build.

    Immutable: with_document() returns a new DeltaIndex and leaves this one
    untouched, so a search that is running keeps a consistent view while a
    document is being added (updates never block or disturb searches).
    """

    def __init__(self, postings=None):
        # term_id -> tuple of TermPostings, one per added document
        self._postings = postings or {}

    def __len__(self):
        return len(self._postings)

    def with_document(self, doc_id, term_fields):
        """
        term_fields: term_id -> field_name -> positions for one new document.
        """
        postings = dict(self._postings)
        for term_id, fields in term_fields.items():
            part = TermPostings.from_dict({doc_id: fields})
            postings[term_id] = postings.get(term_id, ()) + (part,)
        return DeltaIndex(postings)

    def get(self, term_id):
        parts = self._postings.get(term_id)
        return TermPostings.concat(parts) if parts else None


EMPTY_DELTA = DeltaIndex()


class Searcher:

    def __init__(self, barrel_index, barrel_dir="indexes/barrels",
                 max_cached_barrels=None):
        """
        barrel_index: our BarrelIndex
        barrel_dir: directory holding the barrel files
        max_cached_barrels: if set, keeps at most this many barrels open in
            barrel_index.loaded_barrels (oldest closed first).
        """

        if max_cached_barrels is not None and max_cached_barrels < 1:
            raise ValueError("max_cached_barrels must be at least 1")

        self.barrel_index = barrel_index
        self.barrel_dir = barrel_dir
        self.max_cached_barrels = max_cached_barrels
        self.delta = EMPTY_DELTA

        # A BarrelIndex read from disk needs the saved barrel ranges so that
        # get_barrel_id() (used below to group terms) points at the right file
        if not barrel_index.barrels:
            barrel_index.load_ranges(barrel_dir)

    # ------------------------------------------------------------------
    # Array API (used by the engine and ranker)
    # ------------------------------------------------------------------

    def get_term(self, term_id, delta=None):
        """
        One term's postings (saved barrels + added documents), or None.
        """

        delta = self.delta if delta is None else delta

        try:
            main = self.barrel_index.get_term_postings(term_id, self.barrel_dir)
        except FileNotFoundError:
            main = None

        self._evict_cached_barrels()

        return TermPostings.concat([main, delta.get(term_id)])

    def fetch(self, term_ids, delta=None):
        """
        term_id -> TermPostings for every query term (None if no postings).
        """

        unique_ids = list(dict.fromkeys(term_ids))

        return {
            term_id: self.get_term(term_id, delta)
            for term_id in sorted(unique_ids, key=self.barrel_index.get_barrel_id)
        }

    # ------------------------------------------------------------------
    # Dict API (small results, tests and tools)
    # ------------------------------------------------------------------

    def get_postings(self, term_id):
        """
        Returns doc_id -> field_name -> positions for one term.
        """

        postings = self.get_term(term_id)

        return postings.to_dict() if postings is not None else {}

    def search(self, term_ids, mode=MATCH_ALL):
        """
        Finds documents for a list of term IDs.

        mode="all": documents containing every term (default; the project
                    requires all query words to be present)
        mode="any": documents containing at least one term
        """

        if mode not in (MATCH_ALL, MATCH_ANY):
            raise ValueError(f"mode must be '{MATCH_ALL}' or '{MATCH_ANY}'")

        postings_by_term = self.fetch(term_ids)

        if not postings_by_term:
            return SearchResult()

        doc_freqs = {
            term_id: (postings.df if postings is not None else 0)
            for term_id, postings in postings_by_term.items()
        }

        candidates = select_documents(postings_by_term, mode)

        matches = {int(doc_id): {} for doc_id in candidates}

        if len(candidates):
            for term_id, postings in postings_by_term.items():
                if postings is None:
                    continue
                rows = np.searchsorted(postings.doc_ids, candidates)
                rows = np.minimum(rows, postings.df - 1)
                found = postings.doc_ids[rows] == candidates
                for doc_id, row in zip(candidates[found].tolist(), rows[found].tolist()):
                    fields = {}
                    for f_idx, name in enumerate(FIELDS):
                        pos = postings.field_positions(row, f_idx)
                        if len(pos):
                            fields[name] = pos.tolist()
                    matches[doc_id][term_id] = fields

        return SearchResult(matches=matches, doc_freqs=doc_freqs)

    def _evict_cached_barrels(self):

        if self.max_cached_barrels is None:
            return

        cache = self.barrel_index.loaded_barrels

        while len(cache) > self.max_cached_barrels:
            oldest = next(iter(cache))
            del cache[oldest]


def select_documents(postings_by_term, mode):
    """
    Sorted array of doc IDs matching the query.

    AND intersects starting from the rarest term; OR takes the union.
    """

    arrays = [p.doc_ids for p in postings_by_term.values() if p is not None]

    if mode == MATCH_ANY:
        if not arrays:
            return np.zeros(0, dtype=np.uint32)
        return np.unique(np.concatenate(arrays))

    if not arrays or len(arrays) < len(postings_by_term):
        # Some term has no postings: nothing contains every term
        return np.zeros(0, dtype=np.uint32)

    arrays.sort(key=len)
    docs = arrays[0]
    for other in arrays[1:]:
        docs = np.intersect1d(docs, other, assume_unique=True)
        if not len(docs):
            break

    return docs
