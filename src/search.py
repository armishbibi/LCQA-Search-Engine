"""
Search over the barrel-based Inverted Index.

Index structure (from BarrelIndex.search):
    term_id -> doc_id -> field_name -> positions

Only the barrels that hold the query's terms are loaded from disk. Terms are
visited in barrel order so each barrel is loaded once per query.
"""

from dataclasses import dataclass, field
from typing import Dict, List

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


class Searcher:

    def __init__(self, barrel_index, barrel_dir="indexes/barrels",
                 max_cached_barrels=None):
        """
        barrel_index: our BarrelIndex
        barrel_dir: directory holding barrel_<id>.json files
        max_cached_barrels: if set, keeps at most this many barrels cached in
            barrel_index.loaded_barrels (oldest evicted first) to bound RAM.
        """

        if max_cached_barrels is not None and max_cached_barrels < 1:
            raise ValueError("max_cached_barrels must be at least 1")

        self.barrel_index = barrel_index
        self.barrel_dir = barrel_dir
        self.max_cached_barrels = max_cached_barrels

        # A BarrelIndex read from disk needs the saved barrel ranges so that
        # get_barrel_id() (used below to group terms) points at the right file
        if not barrel_index.barrels:
            barrel_index.load_ranges(barrel_dir)

    def get_postings(self, term_id):
        """
        Returns doc_id -> field_name -> positions for one term.
        """

        try:
            postings = self.barrel_index.search(term_id, self.barrel_dir)
        except FileNotFoundError:
            # Barrel file does not exist, so the term has no postings
            postings = {}

        self._evict_cached_barrels()

        return postings

    def search(self, term_ids, mode=MATCH_ALL):
        """
        Finds documents for a list of term IDs.

        mode="all": documents containing every term (default; the project
                    requires all query words to be present)
        mode="any": documents containing at least one term
        """

        if mode not in (MATCH_ALL, MATCH_ANY):
            raise ValueError(f"mode must be '{MATCH_ALL}' or '{MATCH_ANY}'")

        unique_ids = list(dict.fromkeys(term_ids))

        if not unique_ids:
            return SearchResult()

        # Visit terms grouped by barrel so every barrel is loaded only once
        postings_by_term = {}

        for term_id in sorted(unique_ids,
                              key=self.barrel_index.get_barrel_id):
            postings_by_term[term_id] = self.get_postings(term_id)

        doc_freqs = {
            term_id: len(postings)
            for term_id, postings in postings_by_term.items()
        }

        candidate_docs = self._select_documents(postings_by_term, mode)

        if not candidate_docs:
            return SearchResult(matches={}, doc_freqs=doc_freqs)

        if len(unique_ids) == 1:
            term_id = unique_ids[0]
            postings = postings_by_term[term_id]
            matches = {
                doc_id: {term_id: fields}
                for doc_id, fields in postings.items()
            }
        elif mode == MATCH_ALL:
            # Every candidate doc is guaranteed to be in every term's postings
            items = list(postings_by_term.items())
            matches = {
                doc_id: {term_id: postings[doc_id] for term_id, postings in items}
                for doc_id in candidate_docs
            }
        else:
            items = list(postings_by_term.items())
            matches = {
                doc_id: {
                    term_id: postings[doc_id]
                    for term_id, postings in items
                    if doc_id in postings
                }
                for doc_id in candidate_docs
            }

        return SearchResult(matches=matches, doc_freqs=doc_freqs)

    def _select_documents(self, postings_by_term, mode):

        if mode == MATCH_ANY:
            docs = set()
            for postings in postings_by_term.values():
                docs.update(postings.keys())
            return docs

        # AND: intersect starting from the rarest term for speed
        ordered = sorted(postings_by_term.values(), key=len)

        docs = set(ordered[0].keys())

        for postings in ordered[1:]:
            docs &= postings.keys()
            if not docs:
                break

        return docs

    def _evict_cached_barrels(self):

        if self.max_cached_barrels is None:
            return

        cache = self.barrel_index.loaded_barrels

        while len(cache) > self.max_cached_barrels:
            oldest = next(iter(cache))
            del cache[oldest]
