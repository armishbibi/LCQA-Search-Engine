
import json
import os

from src.tokenizer import tokenize_document
from src.lexicon import Lexicon
from src.forward_index import ForwardIndex
from src.inverted_index import InvertedIndex
from src.barrels import BarrelIndex


# File locations
DATA_PATH = "data/sample/sample_documents.jsonl"
INDEX_PATH = "indexes"

# First integration test: only 500 documents
MAX_DOCUMENTS = 500

# Maximum number of terms in each barrel
TERMS_PER_BARREL = 1000


def load_documents(filepath, limit=None):
    documents = []
    seen_ids = set()

    with open(filepath, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            document = json.loads(line)

            required_fields = [
                "doc_id", "title", "content", "context", "metadata"
            ]

            for field in required_fields:
                if field not in document:
                    raise ValueError(
                        f"Missing field '{field}' at line {line_number}"
                    )

            doc_id = document["doc_id"]

            if not isinstance(doc_id, int):
                raise ValueError(f"Invalid doc_id at line {line_number}")

            if doc_id in seen_ids:
                raise ValueError(f"Duplicate doc_id: {doc_id}")

            seen_ids.add(doc_id)
            documents.append(document)

            if limit is not None and len(documents) >= limit:
                break

    return documents


def build_indexes():

    print("Loading documents...")

    documents = load_documents(DATA_PATH, MAX_DOCUMENTS)

    print("Documents loaded:", len(documents))

    print("Tokenizing documents...")

    tokenized_documents = [
        tokenize_document(document)
        for document in documents
    ]

    print("Building lexicon...")

    lexicon = Lexicon()

    for document in tokenized_documents:
        for field in ["title", "content", "context"]:
            lexicon.add_terms(document[field])

    print("Unique terms:", len(lexicon.term_to_id))

    print("Building forward index...")

    forward_index = ForwardIndex(lexicon)

    for document in tokenized_documents:
        forward_index.add_document(document)

    print("Forward index documents:", len(forward_index.get_all()))

    print("Building inverted index...")

    os.makedirs(INDEX_PATH, exist_ok=True)

    inverted_index = InvertedIndex()
    inverted_index.build(forward_index)

    # Save Forward Index
    with open(
        "indexes/forward_index.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            forward_index.get_all(),
            file,
            ensure_ascii=False
        )

    # Save Inverted Index
    with open(
        "indexes/inverted_index.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            inverted_index.get_all(),
            file,
            ensure_ascii=False
        )

    print("Inverted index terms:", len(inverted_index.get_all()))

    print("Building barrels...")

    barrels = BarrelIndex(TERMS_PER_BARREL)
    barrels.build(inverted_index)

    barrel_directory = os.path.join(INDEX_PATH, "barrels")
    barrels.save(barrel_directory)

    # Save lexicon for later use
    os.makedirs(INDEX_PATH, exist_ok=True)

    lexicon_data = {
        "term_to_id": lexicon.term_to_id,
        "id_to_term": lexicon.id_to_term
    }

    with open(
        os.path.join(INDEX_PATH, "lexicon.json"),
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(lexicon_data, file, ensure_ascii=False)

    print("\nIndex building completed successfully!")
    print("Documents indexed:", len(documents))
    print("Unique terms:", len(lexicon.term_to_id))
    print("Number of barrels:", len(barrels.barrels))


if __name__ == "__main__":
    build_indexes()
