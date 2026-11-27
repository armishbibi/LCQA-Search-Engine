
from src.tokenizer import tokenize_document
from src.lexicon import Lexicon
from src.forward_index import ForwardIndex


def test_forward_index_generation():
    documents = [
        {
            "doc_id": 1,
            "title": "What is Zakat?",
            "content": "Zakat is obligatory charity.",
            "context": "Zakat is important."
        },
        {
            "doc_id": 2,
            "title": "What is Salah?",
            "content": "Salah is prayer.",
            "context": "Salah is important."
        }
    ]

    tokenized = [tokenize_document(doc) for doc in documents]

    lexicon = Lexicon()

    for doc in tokenized:
        for field in ["title", "content", "context"]:
            lexicon.add_terms(doc[field])

    forward = ForwardIndex(lexicon)

    for doc in tokenized:
        forward.add_document(doc)

    assert len(forward.get_all()) == 2

    zakat_id = lexicon.get_term_id("zakat")

    assert forward.get_document(1)["title"][zakat_id] == [2]
    assert forward.get_document(1)["content"][zakat_id] == [0]


def test_document_lookup():
    lexicon = Lexicon()
    lexicon.add_terms(["hello"])

    forward = ForwardIndex(lexicon)

    document = {
        "doc_id": 1,
        "title": ["hello"],
        "content": [],
        "context": []
    }

    forward.add_document(document)

    assert forward.get_document(1) is not None
    assert forward.get_document(99) is None


def test_duplicate_document_rejected():
    lexicon = Lexicon()
    forward = ForwardIndex(lexicon)

    document = {
        "doc_id": 1,
        "title": [],
        "content": [],
        "context": []
    }

    forward.add_document(document)

    try:
        forward.add_document(document)
        assert False, "Duplicate document should raise ValueError"
    except ValueError:
        pass
