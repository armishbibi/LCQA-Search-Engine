"""
Search from the saved index files.

SearchEngine loads the Lexicon and the barrel ranges once. Each query then
loads only the barrels that hold its terms:

    query -> QueryProcessor -> Searcher (reads the needed barrels) -> Ranker

Usage, from the repo root, after "python -m src.build_index":

    python -m src.engine "zakat on gold"
    python -m src.engine "fasting ramadan" --any --top 5
    python -m src.engine "prayer" --docs data/processed/documents.jsonl
"""

import argparse
import json
import os
import re
import time

from src.barrels import BarrelIndex
from src.lexicon import Lexicon
from src.query_processor import QueryProcessor
from src.ranking import Ranker, combine_hybrid_scores
from src.search import MATCH_ALL, MATCH_ANY, Searcher
from src.semantic import SemanticIndex

MATCH_SEMANTIC = "semantic"
MATCH_HYBRID = "hybrid"


class SearchEngine:

    def __init__(self, index_dir="indexes", max_cached_barrels=16):
        """
        index_dir: folder written by build_index.py
        max_cached_barrels: barrels kept in memory between queries, to bound RAM
        """

        info_path = os.path.join(index_dir, "index_info.json")

        if not os.path.exists(info_path):
            raise FileNotFoundError(
                f"{info_path} not found. Build the index first: "
                "python -m src.build_index"
            )

        with open(info_path, "r", encoding="utf-8") as file:
            self.info = json.load(file)

        self.lexicon = Lexicon.load(os.path.join(index_dir, "lexicon.json"))

        # Fresh BarrelIndex: nothing is in memory, barrels are read from disk
        self.barrel_index = BarrelIndex()
        self.barrel_dir = os.path.join(index_dir, "barrels")

        self.query_processor = QueryProcessor(self.lexicon)
        self.searcher = Searcher(self.barrel_index, self.barrel_dir, max_cached_barrels)
        self.ranker = Ranker(self.info["total_docs"])

        semantic_path = os.path.join(index_dir, "semantic_index.npz")
        self.semantic_index = (
            SemanticIndex.load(semantic_path)
            if os.path.exists(semantic_path)
            else None
        )

    def search(self, query, mode=MATCH_ALL, top_k=10, hybrid_alpha=0.5):
        """
        Runs one query. Returns the ranked results and what the query used.

        mode:
            MATCH_ALL ("all"):      lexical AND search
            MATCH_ANY ("any"):      lexical OR search
            MATCH_SEMANTIC ("semantic"): Word2Vec/FastText cosine similarity
            MATCH_HYBRID ("hybrid"):     combined lexical + semantic ranking
        """

        start_time = time.perf_counter()

        if mode == MATCH_SEMANTIC:
            if self.semantic_index is None:
                raise FileNotFoundError(
                    "semantic_index.npz not found. Rebuild the index first: "
                    "python -m src.build_index"
                )
            processed = self.query_processor.process(query)
            ranked = self.semantic_index.search(query, top_k=top_k)
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return {
                "query": query,
                "results": ranked,
                "total_matches": len(ranked),
                "unknown_terms": processed.unknown_terms,
                "barrels_used": [],
                "time_ms": elapsed_ms,
            }

        if mode == MATCH_HYBRID:
            processed = self.query_processor.process(query)
            found = self.searcher.search(processed.term_ids, MATCH_ANY)
            lex_limit = max(top_k * 5, 100) if top_k is not None else None
            lexical_ranked = self.ranker.rank(found, top_k=lex_limit)

            if self.semantic_index is not None:
                sem_top = self.semantic_index.search(query, top_k=lex_limit)
                sem_scores = dict(sem_top)
                missing_lex_ids = [
                    doc_id for doc_id, _ in lexical_ranked
                    if doc_id not in sem_scores
                ]
                if missing_lex_ids:
                    sem_scores.update(
                        self.semantic_index.score_documents(query, doc_ids=missing_lex_ids)
                    )
                ranked = combine_hybrid_scores(
                    lexical_ranked,
                    sem_scores,
                    alpha=hybrid_alpha,
                    top_k=top_k,
                )
                total_matches = len(found.matches) or len(ranked)
            else:
                ranked = lexical_ranked[:top_k] if top_k is not None else lexical_ranked
                total_matches = len(found.matches)

            elapsed_ms = (time.perf_counter() - start_time) * 1000
            barrels_used = sorted({
                self.barrel_index.get_barrel_id(term_id)
                for term_id in processed.term_ids
            })
            return {
                "query": query,
                "results": ranked,
                "total_matches": total_matches,
                "unknown_terms": processed.unknown_terms,
                "barrels_used": barrels_used,
                "time_ms": elapsed_ms,
            }

        processed = self.query_processor.process(query)
        found = self.searcher.search(processed.term_ids, mode)
        ranked = self.ranker.rank(found, top_k)

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        barrels_used = sorted({
            self.barrel_index.get_barrel_id(term_id)
            for term_id in processed.term_ids
        })

        return {
            "query": query,
            "results": ranked,                    # [(doc_id, score), ...]
            "total_matches": len(found.matches),
            "unknown_terms": processed.unknown_terms,
            "barrels_used": barrels_used,
            "time_ms": elapsed_ms,
        }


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
