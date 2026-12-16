import math

import pytest

from src.query_processor import QueryProcessor
from src.ranking import Ranker
from src.search import MATCH_ANY, SearchResult, Searcher


def result(matches, doc_freqs):
    return SearchResult(matches=matches, doc_freqs=doc_freqs)


def test_title_match_beats_content_match():
    r = result(
        {
            1: {7: {"content": [3]}},
            2: {7: {"title": [0]}},
            3: {7: {"context": [9]}},
        },
        {7: 3},
    )

    ranked = Ranker(total_docs=100).rank(r)

    assert [doc for doc, _ in ranked] == [2, 1, 3]


def test_rarer_term_scores_higher():
    ranker = Ranker(total_docs=1000)

    assert ranker.idf(1) > ranker.idf(500)
    assert ranker.idf(1000) > 0


def test_idf_formula():
    # BM25: ln(1 + (N - df + 0.5) / (df + 0.5))
    assert Ranker(total_docs=9).idf(4) == pytest.approx(math.log(1 + 5.5 / 4.5))


def test_more_occurrences_score_higher_but_sublinearly():
    ranker = Ranker(total_docs=10)
    one = ranker.score_document({1: {"content": [0]}}, {1: 2})
    five = ranker.score_document({1: {"content": [0, 1, 2, 3, 4]}}, {1: 2})

    assert five > one
    assert five < 5 * one


def test_matching_more_query_terms_scores_higher():
    r = result(
        {
            1: {1: {"content": [0]}},
            2: {1: {"content": [0]}, 2: {"content": [1]}},
        },
        {1: 2, 2: 1},
    )

    ranked = Ranker(total_docs=10).rank(r)

    assert ranked[0][0] == 2


def test_ties_broken_by_doc_id():
    r = result({5: {1: {"content": [0]}}, 3: {1: {"content": [0]}}}, {1: 2})

    assert [d for d, _ in Ranker(total_docs=10).rank(r)] == [3, 5]


def test_top_k():
    r = result({i: {1: {"content": [0]}} for i in range(1, 6)}, {1: 5})

    assert len(Ranker(total_docs=10).rank(r, top_k=2)) == 2


def test_no_matches_returns_empty_list():
    assert Ranker(total_docs=10).rank(SearchResult()) == []


def test_custom_field_weights():
    ranker = Ranker(total_docs=10, field_weights={"title": 1.0, "content": 5.0})
    r = result(
        {1: {1: {"title": [0]}}, 2: {1: {"content": [0]}}},
        {1: 2},
    )

    assert [d for d, _ in ranker.rank(r)] == [2, 1]


def test_invalid_total_docs():
    with pytest.raises(ValueError):
        Ranker(total_docs=0)


def test_end_to_end_single_word(index_env):
    q = QueryProcessor(index_env.lexicon).process("prayer")
    found = Searcher(index_env.new_barrel_index(), index_env.barrel_dir).search(q.term_ids)

    ranked = Ranker(index_env.total_docs).rank(found)

    # doc 1 has "prayer" in title, content and context; doc 2 only in content
    assert [d for d, _ in ranked] == [1, 2]
    assert ranked[0][1] > ranked[1][1]


def test_end_to_end_multiword_any(index_env):
    q = QueryProcessor(index_env.lexicon).process("fasting prayer")
    found = Searcher(index_env.new_barrel_index(), index_env.barrel_dir).search(
        q.term_ids, mode=MATCH_ANY)

    ranked = Ranker(index_env.total_docs).rank(found)

    # doc 2 matches both terms, doc 1 only "prayer"
    assert [d for d, _ in ranked] == [2, 1]


def test_end_to_end_no_match(index_env):
    q = QueryProcessor(index_env.lexicon).process("nothingmatches")
    found = Searcher(index_env.new_barrel_index(), index_env.barrel_dir).search(q.term_ids)

    assert Ranker(index_env.total_docs).rank(found) == []


# ---------------------------------------------------------------------------
# BM25 length normalisation, word position and metadata
# ---------------------------------------------------------------------------

from src.postings import TermPostings
from src.ranking import DocStats


def stats(lengths, answers):
    return DocStats(lengths, answers)


def test_shorter_document_wins_for_equal_frequency():
    # doc 1 and doc 2 both have "zakat" once in content; doc 2's content is 10x longer
    doc_stats = stats([[0, 0, 0], [5, 10, 50], [5, 100, 50]], [0, 10, 10])
    postings = {7: TermPostings.from_dict({1: {"content": [3]}, 2: {"content": [3]}})}

    ranked, total = Ranker(total_docs=2, doc_stats=doc_stats).rank_postings(postings, "all")

    assert total == 2
    assert [doc for doc, _ in ranked] == [1, 2]


def test_early_position_beats_late_position():
    postings = {7: TermPostings.from_dict({1: {"context": [400]}, 2: {"context": [0]}})}

    ranked, _ = Ranker(total_docs=10).rank_postings(postings, "all")

    assert [doc for doc, _ in ranked] == [2, 1]


def test_substantive_answer_metadata_breaks_near_ties():
    doc_stats = stats([[0, 0, 0], [5, 20, 50], [5, 20, 50]], [0, 2, 150])
    postings = {7: TermPostings.from_dict({1: {"content": [3]}, 2: {"content": [3]}})}

    ranked, _ = Ranker(total_docs=10, doc_stats=doc_stats).rank_postings(postings, "all")

    assert [doc for doc, _ in ranked] == [2, 1]


def test_rank_postings_all_vs_any():
    postings = {
        1: TermPostings.from_dict({1: {"content": [0]}, 2: {"content": [0]}}),
        2: TermPostings.from_dict({2: {"content": [1]}, 3: {"title": [0]}}),
    }
    ranker = Ranker(total_docs=10)

    all_docs, all_total = ranker.rank_postings(postings, "all")
    any_docs, any_total = ranker.rank_postings(postings, "any")

    assert [d for d, _ in all_docs] == [2] and all_total == 1
    assert sorted(d for d, _ in any_docs) == [1, 2, 3] and any_total == 3


def test_rank_postings_top_k_matches_full_ranking():
    postings = {7: TermPostings.from_dict({
        d: {"content": list(range(d % 7 + 1))} for d in range(1, 600)
    })}
    ranker = Ranker(total_docs=1000, rerank_depth=50)

    full, _ = ranker.rank_postings(postings, "all")
    top, total = ranker.rank_postings(postings, "all", top_k=10)

    assert total == 599
    assert top == full[:10]
