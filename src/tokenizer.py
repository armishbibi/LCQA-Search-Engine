
import re


def tokenize_text(text):
    """
    Converts text into normalized tokens.

    Steps:
    1. Convert text to lowercase.
    2. Extract individual words.
    3. Return the tokens as a list.
    """

    if not isinstance(text, str):
        return []

    text = text.lower()

    tokens = re.findall(r"[^\W_]+", text, flags=re.UNICODE)

    return tokens


def tokenize_document(document):
    """
    Tokenizes title, content, and context separately.
    """

    return {
        "doc_id": document["doc_id"],

        "title": tokenize_text(document.get("title", "")),

        "content": tokenize_text(document.get("content", "")),

        "context": tokenize_text(document.get("context", ""))
    }
