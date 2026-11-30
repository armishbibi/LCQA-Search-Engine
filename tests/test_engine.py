"""
End-to-end test on the real sample data:

    build_index.py writes the index files -> SearchEngine reads them in a
    fresh session -> only the needed barrels are loaded.
"""

import json
import os

import pytest

import src.build_index as build_index
from src.barrels import count_positions
from src.engine import SearchEngine, lookup_titles
from src.search import MATCH_ANY

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SAMPLE_PATH = os.path.join(REPO_ROOT, "data", "sample", "sample_documents.jsonl")


def build_sample_index(tmp_path, monkeypatch, max_positions):
    """
    Builds the index for the 20 sample documents inside tmp_path.
    build_index.py writes to the relative folder "indexes", so the test
    runs it from tmp_path.
    """

    os.makedirs(tmp_path, exist_ok=True)

    monkeypatch.setattr(build_index, "DATA_PATH", SAMPLE_PATH)
    monkeypatch.setattr(build_index, "MAX_POSITIONS_PER_BARREL", max_positions)
    monkeypatch.chdir(tmp_path)

    build_index.build_indexes()

    return str(tmp_path / "indexes")


@pytest.fixture
def sample_index(tmp_path, monkeypatch):
    # A small limit so the 20 sample documents are split into many barrels
    return build_sample_index(tmp_path, monkeypatch, max_positions=2000)


def test_build_writes_all_index_files(sample_index):
    for name in ("lexicon.json", "forward_index.json", "inverted_index.json",
                 "index_info.json", os.path.join("barrels", "barrel_ranges.json")):
        assert os.path.exists(os.path.join(sample_index, name))

    with open(os.path.join(sample_index, "index_info.json"), encoding="utf-8") as file:
        info = json.load(file)

    assert info["total_docs"] == 20
    assert info["num_barrels"] > 1


def test_barrels_are_balanced(sample_index):
    barrel_dir = os.path.join(sample_index, "barrels")
    engine = SearchEngine(sample_index)

    for barrel_id in range(engine.info["num_barrels"]):
        with open(os.path.join(barrel_dir, f"barrel_{barrel_id}.json"), encoding="utf-8") as file:
            barrel = json.load(file)

        size = sum(count_positions(postings) for postings in barrel.values())

        # Within the limit, unless one term alone is bigger than the limit
        assert size <= 2000 or len(barrel) == 1


def test_single_word_search_from_disk(sample_index):
    engine = SearchEngine(sample_index)

    # Document 1's answer is "It will not be haraam. And Allah Taala knows best"
    output = engine.search("haraam")

    assert 1 in [doc_id for doc_id, _ in output["results"]]
    assert output["unknown_terms"] == []

    # Only the one barrel that holds "haraam" was read from disk
    assert len(output["barrels_used"]) == 1
    assert list(engine.barrel_index.loaded_barrels) == output["barrels_used"]


def test_multi_word_search_needs_all_words(sample_index):
    engine = SearchEngine(sample_index)

    both = {d for d, _ in engine.search("pizza haraam", top_k=None)["results"]}
    pizza = {d for d, _ in engine.search("pizza", top_k=None)["results"]}
    haraam = {d for d, _ in engine.search("haraam", top_k=None)["results"]}

    assert both == pizza & haraam
    assert 1 in both


def test_unknown_word_is_reported(sample_index):
    output = SearchEngine(sample_index).search("haraam qwertyuiop")

    assert output["unknown_terms"] == ["qwertyuiop"]


def test_barrel_limit_does_not_change_results(tmp_path, monkeypatch):
    """
    Splitting into more or fewer barrels must never change what a query returns.
    """

    small = build_sample_index(tmp_path / "small", monkeypatch, max_positions=500)
    large = build_sample_index(tmp_path / "large", monkeypatch, max_positions=None)

    for query in ("haraam", "allah knows best", "prayer fasting", "the"):
        for mode in ("all", MATCH_ANY):
            a = SearchEngine(small).search(query, mode, top_k=None)
            b = SearchEngine(large).search(query, mode, top_k=None)

            assert a["results"] == b["results"]


def test_lookup_titles():
    titles = lookup_titles(SAMPLE_PATH, [1, 3])

    assert set(titles) == {1, 3}
    assert titles[1].startswith("A member of my family ordered a pizza")


def test_missing_index_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_index"):
        SearchEngine(str(tmp_path))
