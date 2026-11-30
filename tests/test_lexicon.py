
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


def test_save_and_load(tmp_path):
    lexicon = Lexicon()
    lexicon.add_terms(["what", "is", "zakat"])

    path = str(tmp_path / "lexicon.json")
    lexicon.save(path)

    loaded = Lexicon.load(path)

    assert loaded.term_to_id == {"what": 0, "is": 1, "zakat": 2}
    # Keys of id_to_term must be integers again after loading
    assert loaded.id_to_term == {0: "what", 1: "is", 2: "zakat"}
    assert loaded.get_term_id("zakat") == 2
    assert loaded.get_term(2) == "zakat"


def test_loaded_lexicon_continues_ids(tmp_path):
    lexicon = Lexicon()
    lexicon.add_terms(["what", "is", "zakat"])

    path = str(tmp_path / "lexicon.json")
    lexicon.save(path)

    loaded = Lexicon.load(path)

    # A new word (for example from an added document) gets the next ID
    assert loaded.add_term("salah") == 3
    assert loaded.add_term("zakat") == 2
