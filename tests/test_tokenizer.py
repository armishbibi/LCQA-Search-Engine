
from src.tokenizer import tokenize_text, tokenize_document


def test_basic_tokenization():
    result = tokenize_text("What is Zakat in Islam?")
    assert result == ["what", "is", "zakat", "in", "islam"]


def test_punctuation_and_capitalization():
    result = tokenize_text("ZAKAT, Charity! ISLAM?")
    assert result == ["zakat", "charity", "islam"]


def test_empty_or_invalid_input():
    assert tokenize_text("") == []
    assert tokenize_text(None) == []


def test_complete_document():
    document = {
        "doc_id": 1,
        "title": "What is Zakat?",
        "content": "Zakat is obligatory charity.",
        "context": "Zakat is mentioned in Quran."
    }

    result = tokenize_document(document)

    assert result["doc_id"] == 1
    assert result["title"] == ["what", "is", "zakat"]
    assert result["content"] == [
        "zakat", "is", "obligatory", "charity"
    ]
