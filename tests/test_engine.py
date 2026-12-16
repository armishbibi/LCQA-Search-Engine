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
from src.semantic import SemanticIndex, SemanticUnavailableError, gensim_available

HAS_GENSIM = gensim_available()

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
    for name in ("lexicon.json", "forward_index.bin", "forward_directory.npy",
                 "doc_stats.npy", "index_info.json",
                 os.path.join("barrels", "barrel_ranges.json"),
                 os.path.join("barrels", "term_directory.npy"),
                 os.path.join("barrels", "barrel_0.bin")):
        assert os.path.exists(os.path.join(sample_index, name))

    with open(os.path.join(sample_index, "index_info.json"), encoding="utf-8") as file:
        info = json.load(file)

    assert info["total_docs"] == 20
    assert info["num_barrels"] > 1
    assert info["semantic_available"] == HAS_GENSIM
    assert os.path.exists(os.path.join(sample_index, "semantic_index.npz")) == HAS_GENSIM


def test_barrels_are_balanced(sample_index):
    barrel_dir = os.path.join(sample_index, "barrels")
    engine = SearchEngine(sample_index)

    directory = engine.barrel_index.directory

    for barrel_id in range(engine.info["num_barrels"]):
        in_barrel = directory[directory["barrel"] == barrel_id]
        size = int(in_barrel["npos"].sum())

        # Within the limit, unless one term alone is bigger than the limit
        assert size <= 2000 or len(in_barrel) == 1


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


# ---------------------------------------------------------------------------
# Dynamic indexing: added documents are searchable at once, survive a
# restart, and never block searches that are running.
# ---------------------------------------------------------------------------

def test_added_document_is_searchable_and_survives_restart(sample_index):
    import shutil
    from frontend.document_store import DocumentStore
    from src.document_adder import DocumentAdder

    docs_path = os.path.join(os.path.dirname(sample_index), "documents.jsonl")
    shutil.copy(SAMPLE_PATH, docs_path)

    engine = SearchEngine(sample_index)
    adder = DocumentAdder(engine, DocumentStore(docs_path), sample_index)

    result = adder.add_document({
        "title": "Is qwzakatqw due on jewellery",
        "content": "Yes, qwzakatqw is due on gold jewellery kept as savings.",
        "context": "A hadith about gold.",
        "metadata": {"answer_length": 9, "context_length": 4},
    })

    assert result["doc_id"] == 21
    assert result["new_terms"] >= 1
    assert engine.info["total_docs"] == 21

    found = engine.search("qwzakatqw gold")
    assert [d for d, _ in found["results"]] == [21]
    if engine.semantic_available:
        assert engine.search("qwzakatqw", mode="semantic", top_k=3)["results"]

    # Old documents are still found together with the new one
    allah = {d for d, _ in engine.search("allah", top_k=None)["results"]}
    assert 1 in allah

    restarted = SearchEngine(sample_index)
    assert restarted.info["total_docs"] == 21
    assert [d for d, _ in restarted.search("qwzakatqw")["results"]] == [21]


def test_adding_documents_does_not_block_searches(sample_index):
    import threading

    engine = SearchEngine(sample_index)
    errors = []
    stop = threading.Event()

    def keep_searching():
        try:
            while not stop.is_set():
                engine.search("allah knows best", "any", top_k=5)
                engine.search("allah", "hybrid", top_k=5)
        except Exception as error:  # pragma: no cover - reported below
            errors.append(error)

    reader = threading.Thread(target=keep_searching)
    reader.start()

    try:
        for i in range(20):
            engine.add_document({
                "doc_id": 100 + i,
                "title": f"qwaddedqw question {i}",
                "content": "allah knows best",
                "context": "context",
                "metadata": {},
            })
    finally:
        stop.set()
        reader.join()

    assert not errors
    found = {d for d, _ in engine.search("qwaddedqw", top_k=None)["results"]}
    assert found == set(range(100, 120))


def test_build_without_gensim_keeps_keyword_search(tmp_path, monkeypatch):
    """Without gensim the index still builds; only semantic search is off."""

    monkeypatch.setattr(build_index, "gensim_available", lambda: False)
    index_dir = build_sample_index(tmp_path, monkeypatch, max_positions=2000)

    assert not os.path.exists(os.path.join(index_dir, "semantic_index.npz"))
    assert not os.path.exists(os.path.join(index_dir, build_index.CORPUS_FILE))
    with open(os.path.join(index_dir, "index_info.json"), encoding="utf-8") as file:
        assert json.load(file)["semantic_available"] is False

    engine = SearchEngine(index_dir)
    assert not engine.semantic_available

    # Keyword search (AND / OR) works as normal
    assert 1 in {d for d, _ in engine.search("allah", top_k=None)["results"]}
    assert engine.search("allah knows", MATCH_ANY, top_k=5)["results"]

    # Semantic mode says clearly why it is unavailable
    with pytest.raises(SemanticUnavailableError, match="gensim"):
        engine.search("allah", "semantic")

    # Hybrid falls back to keyword results and reports it
    hybrid = engine.search("allah", "hybrid", top_k=5)
    assert hybrid["results"]
    assert hybrid["semantic_used"] is False

    # Adding documents still works
    engine.add_document({"doc_id": 500, "title": "qwnogensimqw", "content": "x",
                         "context": "y", "metadata": {}})
    assert [d for d, _ in engine.search("qwnogensimqw")["results"]] == [500]


def test_training_without_gensim_gives_clear_error(monkeypatch):
    import sys
    from src.tokenizer import tokenize_document

    monkeypatch.setitem(sys.modules, "gensim", None)
    monkeypatch.setitem(sys.modules, "gensim.models", None)

    assert not gensim_available()
    with pytest.raises(SemanticUnavailableError, match="pip install gensim"):
        SemanticIndex(vector_size=10).build([tokenize_document({
            "doc_id": 1, "title": "prayer", "content": "daily prayer", "context": "",
        })])


@pytest.mark.skipif(not HAS_GENSIM, reason="gensim is not installed")
def test_output_reports_mode_and_related_words(sample_index):
    engine = SearchEngine(sample_index)

    lexical = engine.search("allah", top_k=3)
    assert lexical["mode"] == "all"
    assert lexical["related_terms"] == {}

    for mode in ("semantic", "hybrid"):
        output = engine.search("allah", mode, top_k=3)
        assert output["mode"] == mode
        assert output["semantic_used"] is True
        assert output["results"]
        related = output["related_terms"]["allah"]
        assert 1 <= len(related) <= 3 and "allah" not in related
