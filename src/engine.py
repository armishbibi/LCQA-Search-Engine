"""
Search from the saved index files.

SearchEngine loads the Lexicon, the barrel directory, the ranking statistics
and the semantic index once. Each query then reads only the postings of its
own terms from the memory-mapped barrels:

    query -> QueryProcessor -> Searcher (term postings) -> Ranker

Documents added while the engine runs (add_document) go into a small
in-memory delta index and are logged to indexes/delta_documents.jsonl, so
they survive a restart. Each search works on an immutable snapshot of the
engine state, so adding a document never blocks or disturbs a search.

Usage, from the repo root, after "python -m src.build_index":

    python -m src.engine "zakat on gold"
    python -m src.engine "fasting ramadan" --any --top 5
    python -m src.engine "prayer" --docs data/processed/documents.jsonl
"""

import argparse
import json
import os
import re
import threading
import time
from dataclasses import dataclass

import numpy as np

from src.barrels import BarrelIndex
from src.build_index import DELTA_FILE, answer_length
from src.forward_index import document_term_fields
from src.lexicon import Lexicon
from src.query_processor import QueryProcessor
from src.ranking import DocStats, Ranker, combine_hybrid_scores
from src.search import EMPTY_DELTA, MATCH_ALL, MATCH_ANY, DeltaIndex, Searcher
from src.semantic import GENSIM_MISSING_MESSAGE, SemanticIndex, SemanticUnavailableError
from src.tokenizer import tokenize_document, tokenize_text

MATCH_SEMANTIC = "semantic"
MATCH_HYBRID = "hybrid"

MODES = (MATCH_ALL, MATCH_ANY, MATCH_SEMANTIC, MATCH_HYBRID)


@dataclass(frozen=True)
class _State:
    """Everything a search reads that a document addition changes."""
    delta: DeltaIndex
    doc_stats: DocStats
    ranker: Ranker
    total_docs: int


class SearchEngine:

    def __init__(self, index_dir="indexes", max_cached_barrels=16):
        """
        index_dir: folder written by build_index.py
        max_cached_barrels: barrel files kept open between queries
        """

        info_path = os.path.join(index_dir, "index_info.json")

        if not os.path.exists(info_path):
            raise FileNotFoundError(
                f"{info_path} not found. Build the index first: "
                "python -m src.build_index"
            )

        with open(info_path, "r", encoding="utf-8") as file:
            self.info = json.load(file)

        self.index_dir = index_dir
        self.lexicon = Lexicon.load(os.path.join(index_dir, "lexicon.json"))

        # Fresh BarrelIndex: barrels are memory-mapped from disk when needed
        self.barrel_index = BarrelIndex()
        self.barrel_dir = os.path.join(index_dir, "barrels")

        self.query_processor = QueryProcessor(self.lexicon)
        self.searcher = Searcher(self.barrel_index, self.barrel_dir, max_cached_barrels)

        stats_path = os.path.join(index_dir, "doc_stats.npy")
        doc_stats = DocStats.load(stats_path) if os.path.exists(stats_path) else None

        semantic_path = os.path.join(index_dir, "semantic_index.npz")
        self.semantic_index = (
            SemanticIndex.load(semantic_path)
            if os.path.exists(semantic_path)
            else None
        )

        total_docs = self.info["total_docs"]
        self._state = _State(
            delta=EMPTY_DELTA,
            doc_stats=doc_stats,
            ranker=Ranker(total_docs, doc_stats=doc_stats),
            total_docs=total_docs,
        )

        self._write_lock = threading.Lock()
        self.delta_path = os.path.join(index_dir, DELTA_FILE)
        self._replay_added_documents()

    # ------------------------------------------------------------------
    # Searching
    # ------------------------------------------------------------------

    @property
    def ranker(self):
        return self._state.ranker

    @property
    def semantic_available(self):
        """False when the index was built without gensim (keyword search only)."""
        return self.semantic_index is not None

    def search(self, query, mode=MATCH_ALL, top_k=10, hybrid_alpha=0.5):
        """
        Runs one query. Returns the ranked results and what the query used.

        mode:
            MATCH_ALL ("all"):           lexical AND search
            MATCH_ANY ("any"):           lexical OR search
            MATCH_SEMANTIC ("semantic"): Word2Vec cosine similarity
            MATCH_HYBRID ("hybrid"):     lexical OR + semantic, combined
        """

        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")

        start_time = time.perf_counter()
        state = self._state
        processed = self.query_processor.process(query)

        if mode == MATCH_SEMANTIC:
            semantic = self._require_semantic()
            ranked = semantic.search(query, top_k=top_k)
            return self._output(query, processed, ranked, len(ranked), [], start_time,
                                mode, semantic_used=True)

        lexical_mode = MATCH_ANY if mode == MATCH_HYBRID else mode
        postings = self.searcher.fetch(processed.term_ids, state.delta)

        if mode == MATCH_HYBRID:
            lex_limit = max(top_k * 5, 100) if top_k is not None else None
            lexical_ranked, total = state.ranker.rank_postings(
                postings, lexical_mode, top_k=lex_limit
            )

            if self.semantic_index is not None:
                sem_scores = dict(self.semantic_index.search(query, top_k=lex_limit))
                missing = [d for d, _ in lexical_ranked if d not in sem_scores]
                if missing:
                    sem_scores.update(
                        self.semantic_index.score_documents(query, doc_ids=missing)
                    )
                ranked = combine_hybrid_scores(
                    lexical_ranked, sem_scores, alpha=hybrid_alpha, top_k=top_k
                )
                total = max(total, len(ranked))
            else:
                ranked = lexical_ranked[:top_k] if top_k is not None else lexical_ranked
        else:
            ranked, total = state.ranker.rank_postings(postings, lexical_mode, top_k=top_k)

        return self._output(query, processed, ranked, total,
                            self._barrels_used(processed.term_ids), start_time, mode,
                            semantic_used=mode == MATCH_HYBRID and self.semantic_available)

    def _require_semantic(self):
        if self.semantic_index is None:
            raise SemanticUnavailableError(GENSIM_MISSING_MESSAGE)
        return self.semantic_index

    def _barrels_used(self, term_ids):
        directory = self.barrel_index.directory
        used = set()
        for term_id in term_ids:
            if directory is not None and term_id < len(directory):
                barrel = int(directory[term_id]["barrel"])
                if barrel >= 0:
                    used.add(barrel)
        return sorted(used)

    def related_terms(self, query, per_word=3):
        """
        Words close in meaning to each query word, from the Word2Vec vectors
        ({query word: [similar words]}). Shows why semantic results match.
        """
        if self.semantic_index is None:
            return {}
        related = {}
        for word in dict.fromkeys(tokenize_text(query)):
            similar = [w for w, _ in self.semantic_index.most_similar(word, topn=per_word)]
            if similar:
                related[word] = similar
        return related

    def _output(self, query, processed, ranked, total, barrels_used, start_time,
                mode, semantic_used=False):
        return {
            "query": query,
            "results": ranked,                    # [(doc_id, score), ...]
            "total_matches": total,
            "unknown_terms": processed.unknown_terms,
            "barrels_used": barrels_used,
            "time_ms": (time.perf_counter() - start_time) * 1000,
            "mode": mode,
            # False for hybrid without a semantic index (keyword results only)
            "semantic_used": semantic_used,
            "related_terms": self.related_terms(query) if semantic_used else {},
        }

    # ------------------------------------------------------------------
    # Adding documents
    # ------------------------------------------------------------------

    def add_document(self, document):
        """
        Indexes one new document (with its doc_id already assigned) so it is
        searchable straight away, and logs it so it survives a restart.

        Searches running at the same time are not blocked: they keep using
        the previous snapshot until the new one is published.
        """

        with self._write_lock:
            new_terms = self._apply_document(document)

            with open(self.delta_path, "a", encoding="utf-8") as file:
                file.write(json.dumps(document, ensure_ascii=False) + "\n")
                file.flush()
                os.fsync(file.fileno())

        return {
            "doc_id": document["doc_id"],
            "new_terms": new_terms,
            "total_terms": len(self.lexicon.term_to_id),
            "total_docs": self.info["total_docs"],
            "total_barrels": self.info["num_barrels"],
        }

    def _apply_document(self, document):
        doc_id = int(document["doc_id"])
        tokenized = tokenize_document(document)

        old_terms = self.lexicon.next_id
        for name in ("title", "content", "context"):
            self.lexicon.add_terms(tokenized[name])

        term_fields = document_term_fields(self.lexicon, tokenized)

        state = self._state
        doc_stats = state.doc_stats or DocStats(np.zeros((0, 3)), np.zeros(0))
        doc_stats = doc_stats.with_document(
            doc_id,
            [len(tokenized[name]) for name in ("title", "content", "context")],
            answer_length(document),
        )
        total_docs = state.total_docs + 1

        if self.semantic_index is not None:
            self.semantic_index.add_document(
                doc_id, tokenized["title"], tokenized["content"], tokenized["context"]
            )

        new_state = _State(
            delta=state.delta.with_document(doc_id, term_fields),
            doc_stats=doc_stats,
            ranker=Ranker(total_docs, doc_stats=doc_stats),
            total_docs=total_docs,
        )

        # Publish: a single reference assignment, atomic for readers
        self._state = new_state
        self.searcher.delta = new_state.delta
        self.info["total_docs"] = total_docs
        self.info["unique_terms"] = self.lexicon.next_id

        return self.lexicon.next_id - old_terms

    def _replay_added_documents(self):
        if not os.path.exists(self.delta_path):
            return
        with open(self.delta_path, "r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    self._apply_document(json.loads(line))


def lookup_titles(docs_path, doc_ids):
    """
    Finds the titles of a few documents by reading documents.jsonl once.

    Only for showing results in the terminal. Lines start with
    {"doc_id": N, so the ID is read from the start of the line and only
    the wanted lines are fully parsed.
    """

    wanted = set(doc_ids)
    titles = {}
    id_pattern = re.compile(r'^\{"doc_id":\s*(\d+)')

    with open(docs_path, "r", encoding="utf-8") as file:

        for line in file:

            if not wanted:
                break

            match = id_pattern.match(line)

            if match and int(match.group(1)) not in wanted:
                continue

            document = json.loads(line)

            if document["doc_id"] in wanted:
                titles[document["doc_id"]] = document["title"]
                wanted.discard(document["doc_id"])

    return titles


def main():

    parser = argparse.ArgumentParser(description="Search the saved index.")
    parser.add_argument("query", help="words to search for")
    parser.add_argument("--any", action="store_true",
                        help="match documents with any word (default: all words)")
    parser.add_argument("--semantic", action="store_true",
                        help="semantic search using Word2Vec/FastText embeddings")
    parser.add_argument("--hybrid", action="store_true",
                        help="hybrid lexical + semantic search")
    parser.add_argument("--top", type=int, default=10, help="number of results")
    parser.add_argument("--index", default="indexes", help="index folder")
    parser.add_argument("--docs", help="documents.jsonl, to show result titles")
    args = parser.parse_args()

    start_time = time.perf_counter()
    engine = SearchEngine(args.index)
    load_ms = (time.perf_counter() - start_time) * 1000

    print(f"Loaded lexicon ({len(engine.lexicon.term_to_id)} terms) and "
          f"barrel ranges ({engine.info['num_barrels']} barrels) in {load_ms:.0f} ms")

    if args.semantic:
        mode = MATCH_SEMANTIC
    elif args.hybrid:
        mode = MATCH_HYBRID
    elif args.any:
        mode = MATCH_ANY
    else:
        mode = MATCH_ALL
    if mode in (MATCH_SEMANTIC, MATCH_HYBRID) and not engine.semantic_available:
        print("WARNING: " + GENSIM_MISSING_MESSAGE)
        if mode == MATCH_SEMANTIC:
            raise SystemExit(1)

    output = engine.search(args.query, mode, args.top)

    if output["unknown_terms"]:
        print("Not in the index (ignored):", ", ".join(output["unknown_terms"]))

    print(f"Matching documents: {output['total_matches']} "
          f"(search took {output['time_ms']:.1f} ms)")
    print(f"Barrels loaded: {output['barrels_used']} "
          f"out of {engine.info['num_barrels']}")

    doc_ids = [doc_id for doc_id, _ in output["results"]]
    titles = lookup_titles(args.docs, doc_ids) if args.docs else {}

    for rank, (doc_id, score) in enumerate(output["results"], start=1):

        line = f"{rank:>3}. doc {doc_id:<6} score {score:.3f}"

        if doc_id in titles:
            line += "  " + titles[doc_id][:80]

        print(line)


if __name__ == "__main__":
    main()
