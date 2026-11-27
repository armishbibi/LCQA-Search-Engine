
from src.lexicon import Lexicon


def test_add_terms():
    lexicon = Lexicon()

    ids = lexicon.add_terms(["what", "is", "zakat"])

    assert ids == [0, 1, 2]
    assert lexicon.next_id == 3


def test_duplicate_terms():
    lexicon = Lexicon()

    first_id = lexicon.add_term("zakat")
    second_id = lexicon.add_term("zakat")

    assert first_id == second_id
    assert lexicon.next_id == 1


def test_term_lookup():
    lexicon = Lexicon()
    lexicon.add_terms(["zakat", "charity"])

    assert lexicon.get_term_id("zakat") == 0
    assert lexicon.get_term(1) == "charity"


def test_unknown_term():
    lexicon = Lexicon()

    assert lexicon.get_term_id("unknown") is None
    assert lexicon.get_term(100) is None
