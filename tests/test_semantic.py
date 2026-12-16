import os
import time

import pytest

import src.build_index as build_index
from src.engine import MATCH_HYBRID, MATCH_SEMANTIC, SearchEngine
from src.ranking import Ranker, combine_hybrid_scores
from src.search import MATCH_ALL, MATCH_ANY, SearchResult
from src.semantic import SemanticIndex, gensim_available
from src.tokenizer import tokenize_document


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SAMPLE_PATH = os.path.join(REPO_ROOT, "data", "sample", "sample_documents.jsonl")

# Training Word2Vec needs gensim; keyword-search tests run without it.
requires_gensim = pytest.mark.skipif(
    not gensim_available(), reason="gensim is not installed (semantic search optional)"
)


@pytest.fixture
def sample_docs():
    return [
        tokenize_document({
            "doc_id": 1,
            "title": "Prayer and salat in Islam",
            "content": "How to perform daily prayer salat with devotion and focus.",
            "context": "Muslims perform five daily prayers.",
        }),
        tokenize_document({
            "doc_id": 2,
            "title": "Fasting during Ramadan",
            "content": "Fasting in the month of Ramadan is obligatory for believers.",
            "context": "Dawn to sunset fasting in Ramadan.",
        }),
        tokenize_document({
            "doc_id": 3,
            "title": "Zakat on gold and silver",
            "content": "Paying zakat charity on gold and silver savings every year.",
            "context": "Nisab threshold for zakat on gold.",
        }),
        tokenize_document({
            "doc_id": 4,
            "title": "Hajj pilgrimage to Makkah",
            "content": "Performing hajj pilgrimage once in a lifetime if able.",
            "context": "Pilgrimage rites in Makkah.",
        }),
    ]


@requires_gensim
def test_semantic_index_build_and_search(sample_docs):
    sem = SemanticIndex(vector_size=50, epochs=25, seed=42)
    sem.build(sample_docs)

    results = sem.search("prayer", top_k=3)
    assert results
    assert results[0][0] == 1

    multi_results = sem.search("zakat gold silver charity year", top_k=3)
    assert multi_results
    assert multi_results[0][0] == 3


@requires_gensim
def test_semantic_subword_oov_fallback(sample_docs):
    sem = SemanticIndex(vector_size=50, epochs=25, seed=42)
    sem.build(sample_docs)

    # "praying" and "fasted" are not exact tokens in sample_docs,
    # but subword character n-grams should match "prayer"/"pray" and "fasting"
    vec = sem.get_word_vector("praying")
    assert vec is not None

    results = sem.search("praying", top_k=2)
    assert results
    assert results[0][0] == 1


@requires_gensim
def test_semantic_save_load_roundtrip(sample_docs, tmp_path):
    sem = SemanticIndex(vector_size=40, epochs=15, seed=7)
    sem.build(sample_docs)

    path = tmp_path / "semantic_index.npz"
    sem.save(str(path))
    loaded = SemanticIndex.load(str(path))

    assert loaded.search("zakat gold", top_k=4) == sem.search("zakat gold", top_k=4)
    assert loaded.similarity("prayer", "salat") == pytest.approx(
        sem.similarity("prayer", "salat")
    )


@requires_gensim
def test_semantic_incremental_add_document(sample_docs):
    sem = SemanticIndex(vector_size=40, epochs=15, seed=7)
    sem.build(sample_docs)

    new_doc = tokenize_document({
        "doc_id": 5,
        "title": "Charity and sadaqah",
        "content": "Giving voluntary charity sadaqah helps the community.",
        "context": "Sadaqah and zakat.",
    })
    sem.add_document(5, new_doc["title"], new_doc["content"], new_doc["context"])

    results = sem.search("sadaqah", top_k=3)
    assert 5 in [doc_id for doc_id, _ in results]


def test_ranking_proximity_boost_prefers_adjacent_terms():
    # Both docs have identical term frequencies in content,
    # but doc 2 has terms adjacent [10, 11] while doc 1 has [1, 50].
    sr = SearchResult(
        matches={
            1: {10: {"content": [1]}, 20: {"content": [50]}},
            2: {10: {"content": [10]}, 20: {"content": [11]}},
        },
        doc_freqs={10: 2, 20: 2},
    )
    ranked = Ranker(total_docs=100).rank(sr)
    assert [doc_id for doc_id, _ in ranked] == [2, 1]
    assert ranked[0][1] > ranked[1][1]


def test_combine_hybrid_scores():
    lexical = [(1, 10.0), (2, 5.0)]
    semantic = {1: 0.2, 2: 0.9, 3: 0.8}
    combined = combine_hybrid_scores(lexical, semantic, alpha=0.5, top_k=3)

    assert len(combined) == 3
    # doc 2: 0.5*(0.5) + 0.5*(0.9) = 0.70
    # doc 1: 0.5*(1.0) + 0.5*(0.2) = 0.60
    # doc 3: 0.5*(0.0) + 0.5*(0.8) = 0.40
    assert [d for d, _ in combined] == [2, 1, 3]


@requires_gensim
def test_engine_semantic_and_hybrid_on_sample_data(tmp_path, monkeypatch):
    os.makedirs(tmp_path, exist_ok=True)
    monkeypatch.setattr(build_index, "DATA_PATH", SAMPLE_PATH)
    monkeypatch.setattr(build_index, "MAX_POSITIONS_PER_BARREL", 2000)
    monkeypatch.chdir(tmp_path)

    build_index.build_indexes()
    index_dir = str(tmp_path / "indexes")
    assert os.path.exists(os.path.join(index_dir, "semantic_index.npz"))

    engine = SearchEngine(index_dir)

    # Single-word semantic & hybrid
    sem_single = engine.search("haraam", mode=MATCH_SEMANTIC, top_k=5)
    assert sem_single["results"]
    assert sem_single["time_ms"] < 500

    hyb_single = engine.search("haraam", mode=MATCH_HYBRID, top_k=5)
    assert hyb_single["results"]
    assert 1 in [doc_id for doc_id, _ in hyb_single["results"]]
    assert hyb_single["time_ms"] < 500

    # 5-word semantic & hybrid
    query_5 = "ordered pizza from restaurant haraam"
    sem_multi = engine.search(query_5, mode=MATCH_SEMANTIC, top_k=5)
    assert sem_multi["results"]
    assert sem_multi["time_ms"] < 1500

    hyb_multi = engine.search(query_5, mode=MATCH_HYBRID, top_k=5)
    assert hyb_multi["results"]
    assert 1 in [doc_id for doc_id, _ in hyb_multi["results"]]
    assert hyb_multi["time_ms"] < 1500


@requires_gensim
def test_query_latency_benchmark_5000_docs(tmp_path, monkeypatch):
    """
    Verifies single-word (< 500 ms) and 5-word (< 1500 ms) query latency
    on a 5,000-document index across lexical, semantic, and hybrid modes.
    """
    import json

    corpus_path = tmp_path / "bench_docs.jsonl"
    topics = [
        ("prayer salat", "performing daily prayer salat in mosque with congregation"),
        ("zakat charity", "paying zakat on gold silver savings and wealth annually"),
        ("fasting ramadan", "fasting during the blessed month of ramadan dawn sunset"),
        ("hajj pilgrimage", "pilgrimage to makkah performing tawaf and saee rites"),
        ("halal food", "eating halal meat and avoiding haraam ingredients restaurant"),
    ]

    with open(corpus_path, "w", encoding="utf-8") as f:
        for doc_id in range(1, 5001):
            t_title, t_body = topics[doc_id % len(topics)]
            record = {
                "doc_id": doc_id,
                "title": f"{t_title} question {doc_id}",
                "content": f"Detailed answer about {t_body} number {doc_id % 100}.",
                "context": f"Supporting reference for {t_title} topic.",
                "metadata": {"source": "benchmark"},
            }
            f.write(json.dumps(record) + "\n")

    monkeypatch.setattr(build_index, "DATA_PATH", str(corpus_path))
    monkeypatch.setattr(build_index, "MAX_POSITIONS_PER_BARREL", 25000)
    monkeypatch.chdir(tmp_path)

    build_index.build_indexes()
    engine = SearchEngine(str(tmp_path / "indexes"))

    single_word = "prayer"
    five_words = "performing daily prayer salat congregation"

    for mode in (MATCH_ALL, MATCH_ANY, MATCH_SEMANTIC, MATCH_HYBRID):
        t0 = time.perf_counter()
        res1 = engine.search(single_word, mode=mode, top_k=10)
        elapsed1 = (time.perf_counter() - t0) * 1000
        assert res1["results"], f"No results for single-word in mode={mode}"
        assert elapsed1 < 500.0, f"Single-word {mode} took {elapsed1:.1f} ms (>= 500 ms)"

        t0 = time.perf_counter()
        res5 = engine.search(five_words, mode=mode, top_k=10)
        elapsed5 = (time.perf_counter() - t0) * 1000
        assert res5["results"], f"No results for 5-word in mode={mode}"
        assert elapsed5 < 1500.0, f"5-word {mode} took {elapsed5:.1f} ms (>= 1500 ms)"
