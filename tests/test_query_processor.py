from src.query_processor import QueryProcessor


def make(index_env):
    return QueryProcessor(index_env.lexicon)


def test_single_word(index_env):
    q = make(index_env).process("prayer")

    assert q.tokens == ["prayer"]
    assert q.term_ids == [index_env.lexicon.get_term_id("prayer")]
    assert q.unknown_terms == []
    assert not q.is_empty


def test_normalizes_case_and_punctuation(index_env):
    q = make(index_env).process("  PRAYER!!  ")

    assert q.tokens == ["prayer"]
    assert q.term_ids == [index_env.lexicon.get_term_id("prayer")]


def test_multiword_keeps_order(index_env):
    q = make(index_env).process("Fasting in Prayer")
    lex = index_env.lexicon

    assert q.tokens == ["fasting", "in", "prayer"]
    assert q.term_ids == [lex.get_term_id(t) for t in ("fasting", "in", "prayer")]


def test_stop_words_are_kept(index_env):
    q = make(index_env).process("fasting and prayer")

    assert "and" in q.tokens
    assert index_env.lexicon.get_term_id("and") in q.term_ids


def test_unknown_terms_are_ignored(index_env):
    q = make(index_env).process("prayer xyzzy zakat")
    lex = index_env.lexicon

    assert q.term_ids == [lex.get_term_id("prayer"), lex.get_term_id("zakat")]
    assert q.unknown_terms == ["xyzzy"]


def test_all_unknown_is_empty(index_env):
    q = make(index_env).process("foo bar")

    assert q.term_ids == []
    assert q.unknown_terms == ["foo", "bar"]
    assert q.is_empty


def test_empty_and_invalid_queries(index_env):
    proc = make(index_env)

    for bad in ("", "   ", "!!! ???", None, 123):
        q = proc.process(bad)
        assert q.term_ids == []
        assert q.is_empty


def test_duplicate_terms_collapsed(index_env):
    q = make(index_env).process("prayer prayer PRAYER zakat")
    lex = index_env.lexicon

    assert q.tokens == ["prayer", "prayer", "prayer", "zakat"]
    assert q.term_ids == [lex.get_term_id("prayer"), lex.get_term_id("zakat")]
