"""
Tests for frontend/results.py.

Streamlit is replaced by a small fake that records every call, so these tests
run without a browser and without Streamlit installed. The end-to-end tests
build the real sample index and search it with SearchEngine.
"""

import importlib
import os
import sys

import pytest

from tests.test_engine import SAMPLE_PATH, build_sample_index


class FakeStreamlit:
    """Records calls like st.markdown(...), st.columns(...) and st.expander(...)."""

    def __init__(self, log=None, session_state=None):
        self.log = [] if log is None else log
        self.session_state = {} if session_state is None else session_state

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __getattr__(self, name):

        def call(*args, **kwargs):
            self.log.append((name, args, kwargs))

            if name == "columns":
                count = args[0] if isinstance(args[0], int) else len(args[0])
                return [FakeStreamlit(self.log, self.session_state) for _ in range(count)]
            if name in ("container", "expander"):
                return FakeStreamlit(self.log, self.session_state)
            if name == "button":
                return False
            return None

        return call

    def calls(self, name):
        return [entry for entry in self.log if entry[0] == name]

    def text(self):
        """Everything shown with markdown, caption, metric, info and warning."""
        shown = []
        for name, args, _ in self.log:
            if name in ("markdown", "caption", "info", "warning", "expander"):
                shown.append(str(args[0]))
            elif name == "metric":
                shown.append(f"{args[0]}: {args[1]}")
        return "\n".join(shown)


@pytest.fixture
def fake_st(monkeypatch):
    fake = FakeStreamlit()
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    return fake


@pytest.fixture
def results(fake_st):
    import frontend.results as module
    return importlib.reload(module)  # binds the module to the fake Streamlit


# ---------------------------------------------------------------- text helpers

def test_highlight_marks_whole_words_only(results):
    out = results.highlight("Prayer and pray. PRAY!", {"pray"})
    assert out.count('<mark class="lcqa-hit">') == 2
    assert "Prayer" in out and '<mark class="lcqa-hit">Prayer' not in out
    assert '<mark class="lcqa-hit">PRAY</mark>' in out


def test_highlight_escapes_html_and_dollar_signs(results):
    out = results.highlight("<script>alert(1)</script> costs $5\nnext", {"alert"})
    assert "<script>" not in out
    assert "&lt;script&gt;" in out
    assert "$" not in out and "&#36;5" in out
    assert "<br>" in out


def test_query_terms_leave_out_unknown_words(results):
    output = {"query": "Zakat on GOLD qwertyuiop", "unknown_terms": ["qwertyuiop"]}
    assert results.get_query_terms(output) == {"zakat", "on", "gold"}


def test_split_passages_drops_d_markers(results):
    assert results.split_passages("first <D> second<D>  <D>third") == ["first", "second", "third"]
    assert results.split_passages(None) == []


def test_shorten(results):
    assert results.shorten("one two three", 5) == ("one two three", False)
    assert results.shorten("one two three four", 2) == ("one two …", True)


def test_snippet_is_centred_on_the_first_hit(results):
    words = [f"w{i}" for i in range(200)]
    words[120] = "zakat"
    snippet = results.make_snippet(" ".join(words), {"zakat"}, max_words=20)
    assert "zakat" in snippet
    assert snippet.startswith("… ") and snippet.endswith(" …")
    assert len(snippet.replace("…", "").split()) == 20


def test_snippet_near_the_end_keeps_full_length(results):
    words = [f"w{i}" for i in range(100)] + ["zakat"]
    snippet = results.make_snippet(" ".join(words), {"zakat"}, max_words=20)
    assert snippet.endswith("zakat")
    assert len(snippet.replace("…", "").split()) == 20


def test_best_passage_has_most_hits(results):
    passages = ["no match", "zakat once", "zakat and zakat again"]
    assert results.best_passage(passages, {"zakat"}) == "zakat and zakat again"


def test_fetch_documents_accepts_list_or_dict(results):
    docs = [{"doc_id": 3, "title": "a"}, {"doc_id": 5, "title": "b"}]
    assert set(results.fetch_documents(lambda ids: docs, [3, 5])) == {3, 5}
    assert set(results.fetch_documents(lambda ids: {"3": docs[0]}, [3])) == {3}
    assert results.fetch_documents(lambda ids: None, [3]) == {}
    assert results.fetch_documents(lambda ids: docs, []) == {}


def test_make_get_documents_seeks_to_the_right_records(results):
    get_documents = results.make_get_documents(SAMPLE_PATH)
    found = get_documents([17, 2, 999])

    assert set(found) == {2, 17}
    assert found[2]["doc_id"] == 2 and found[17]["doc_id"] == 17
    assert found[17]["title"]


# ------------------------------------------------------------- end to end

@pytest.fixture
def engine(tmp_path, monkeypatch):
    from src.engine import SearchEngine
    index_dir = build_sample_index(tmp_path, monkeypatch, max_positions=2000)
    return SearchEngine(index_dir)


def test_render_results_shows_stats_and_every_result(results, fake_st, engine):
    output = engine.search("pizza haraam", top_k=10)
    results.render_results(output, results.make_get_documents(SAMPLE_PATH))

    shown = fake_st.text()
    assert "Matching documents: 1" in shown
    assert "Barrels loaded: 2" in shown
    assert "Barrels read: " + ", ".join(map(str, output["barrels_used"])) in shown
    assert "#1" in shown and "Score" in shown
    assert '<mark class="lcqa-hit">pizza</mark>' in shown
    assert "<D>" not in shown  # passage markers are not displayed
    assert len(fake_st.calls("container")) == len(output["results"])


def test_render_results_pages_through_results(results, fake_st, engine):
    output = engine.search("the allah", mode="any", top_k=20)
    assert len(output["results"]) > results.RESULTS_PER_PAGE

    requested = []

    def get_documents(doc_ids):
        requested.append(list(doc_ids))
        return results.make_get_documents(SAMPLE_PATH)(doc_ids)

    results.render_results(output, get_documents)
    assert requested[-1] == [doc_id for doc_id, _ in output["results"][:10]]
    assert "Page 1 of 2" in fake_st.text()

    # Clicking Next calls change_page(+1) before the rerun
    results.change_page(1)
    results.render_results(output, get_documents)
    assert requested[-1] == [doc_id for doc_id, _ in output["results"][10:20]]
    assert "#11" in fake_st.text()

    # A new query starts again on page 1
    results.render_results(engine.search("allah", top_k=20), get_documents)
    assert fake_st.session_state[results.PAGE_KEY] == 0


def test_render_results_explains_unknown_words(results, fake_st, engine):
    output = engine.search("qwertyuiop")
    results.render_results(output, lambda ids: [])

    shown = fake_st.text()
    assert "qwertyuiop" in shown
    assert "None of these words are in the index" in shown


def test_render_results_handles_missing_documents(results, fake_st, engine):
    output = engine.search("pizza", top_k=5)
    results.render_results(output, lambda ids: [])
    assert "could not be loaded" in fake_st.text()


def test_render_results_ignores_empty_output(results, fake_st):
    results.render_results(None, lambda ids: [])
    results.render_results({"query": "  ", "results": []}, lambda ids: [])
    assert fake_st.log == []


def test_get_related_terms_flattens_word2vec_neighbours(results):
    output = {"related_terms": {"salah": ["namaz", "prayer"], "wudu": ["ablution"]}}
    assert results.get_related_terms(output) == {"namaz", "prayer", "ablution"}
    assert results.get_related_terms({}) == set()
