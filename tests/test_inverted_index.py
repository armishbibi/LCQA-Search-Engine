
from src.tokenizer import tokenize_document
from src.lexicon import Lexicon
from src.forward_index import ForwardIndex
from src.inverted_index import InvertedIndex


def test_inverted_index_generation():
    documents = [
        {
            "doc_id": 1,
            "title": "What is Zakat?",
            "content": "Zakat is charity.",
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

    inverted = InvertedIndex()
    inverted.build(forward)

    zakat_id = lexicon.get_term_id("zakat")
    postings = inverted.search(zakat_id)

    assert 1 in postings
    assert 2 not in postings
    assert postings[1]["title"] == [2]
    assert postings[1]["content"] == [0]


def test_common_term_appears_in_multiple_documents():
    documents = [
        {
            "doc_id": 1,
            "title": "Islam",
            "content": "Islam is important.",
            "context": ""
        },
        {
            "doc_id": 2,
            "title": "Islam",
            "content": "Islam teaches peace.",
            "context": ""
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

    inverted = InvertedIndex()
    inverted.build(forward)

    islam_id = lexicon.get_term_id("islam")

    assert set(inverted.search(islam_id).keys()) == {1, 2}
