import pytest

from src.query_processor import QueryProcessor
from src.search import MATCH_ALL, MATCH_ANY, Searcher


def ids(index_env, *words):
    return [index_env.lexicon.get_term_id(w) for w in words]


def disk_searcher(index_env, **kwargs):
    return Searcher(index_env.new_barrel_index(), index_env.barrel_dir, **kwargs)


def test_single_word_returns_documents_and_positions(index_env):
    result = disk_searcher(index_env).search(ids(index_env, "prayer"))
    prayer = index_env.lexicon.get_term_id("prayer")

    assert sorted(result.doc_ids) == [1, 2]
    # doc 1: title "prayer in islam" -> 0, content "how to pray salat daily prayer" -> 5
    assert result.matches[1][prayer]["title"] == [0]
    assert result.matches[1][prayer]["content"] == [5]
    assert result.matches[1][prayer]["context"] == [1]
    assert result.matches[2][prayer] == {"content": [4]}
    assert result.doc_freqs == {prayer: 2}


def test_multiword_all_requires_every_term(index_env):
    result = disk_searcher(index_env).search(ids(index_env, "prayer", "fasting"),
                                             mode=MATCH_ALL)

    assert result.doc_ids == [2]
    assert set(result.matches[2]) == set(ids(index_env, "prayer", "fasting"))


def test_multiword_terms_need_not_be_adjacent(index_env):
    # "fasting ... prayer" are not next to each other in doc 2
    result = disk_searcher(index_env).search(ids(index_env, "fasting", "ramadan", "prayer"))

    assert result.doc_ids == [2]


def test_multiword_any_returns_union(index_env):
    result = disk_searcher(index_env).search(ids(index_env, "prayer", "zakat"),
                                             mode=MATCH_ANY)

    assert sorted(result.doc_ids) == [1, 2, 3]


def test_doc_freqs_use_full_postings_even_when_and_filters(index_env):
    prayer, fasting = ids(index_env, "prayer", "fasting")
    result = disk_searcher(index_env).search([prayer, fasting], mode=MATCH_ALL)

    assert result.doc_freqs[prayer] == 2
    assert result.doc_freqs[fasting] == 1


def test_all_mode_no_common_document(index_env):
    result = disk_searcher(index_env).search(ids(index_env, "zakat", "hajj"))

    assert result.matches == {}


def test_no_terms_returns_empty(index_env):
    result = disk_searcher(index_env).search([])

    assert result.matches == {}
    assert result.doc_freqs == {}


def test_term_with_no_postings(index_env):
    # an ID that exists in no barrel: barrel exists or not, no documents come back
    result = disk_searcher(index_env).search([10_000])

    assert result.matches == {}


def test_end_to_end_with_query_processor_ignores_unknown(index_env):
    q = QueryProcessor(index_env.lexicon).process("zakat qwertyuiop")
    result = disk_searcher(index_env).search(q.term_ids)

    assert result.doc_ids == [3]


def test_no_match_query(index_env):
    q = QueryProcessor(index_env.lexicon).process("nonexistentword")
    result = disk_searcher(index_env).search(q.term_ids)

    assert q.is_empty
    assert result.matches == {}


def test_only_required_barrels_are_loaded(index_env):
    barrel_index = index_env.new_barrel_index()
    searcher = Searcher(barrel_index, index_env.barrel_dir)

    zakat = index_env.lexicon.get_term_id("zakat")
    searcher.search([zakat])

    assert list(barrel_index.loaded_barrels) == [barrel_index.get_barrel_id(zakat)]
    assert index_env.num_barrels > 1
    assert len(barrel_index.loaded_barrels) < index_env.num_barrels


def test_each_barrel_loaded_once_per_query(index_env, monkeypatch):
    barrel_index = index_env.new_barrel_index()
    loads = []
    original = barrel_index.load_barrel

    def counting_load(barrel_id, directory="indexes/barrels"):
        if barrel_id not in barrel_index.loaded_barrels:
            loads.append(barrel_id)
        return original(barrel_id, directory)

    monkeypatch.setattr(barrel_index, "load_barrel", counting_load)

    term_ids = ids(index_env, "prayer", "fasting", "zakat", "hajj")
    Searcher(barrel_index, index_env.barrel_dir).search(term_ids, mode=MATCH_ANY)

    assert len(loads) == len(set(loads))


def test_cache_limit_evicts_old_barrels(index_env):
    barrel_index = index_env.new_barrel_index()
    searcher = Searcher(barrel_index, index_env.barrel_dir, max_cached_barrels=1)

    term_ids = ids(index_env, "prayer", "fasting", "zakat", "hajj")
    result = searcher.search(term_ids, mode=MATCH_ANY)

    assert len(barrel_index.loaded_barrels) <= 1
    assert sorted(result.doc_ids) == [1, 2, 3, 4]


def test_works_with_barrels_built_in_memory(index_env):
    searcher = Searcher(index_env.built_barrels, index_env.barrel_dir)
    result = searcher.search(ids(index_env, "prayer"))

    assert sorted(result.doc_ids) == [1, 2]


def test_invalid_arguments(index_env):
    with pytest.raises(ValueError):
        disk_searcher(index_env).search([1], mode="nearby")

    with pytest.raises(ValueError):
        disk_searcher(index_env, max_cached_barrels=0)
