
import json
import os
import time

from src.tokenizer import tokenize_document
from src.lexicon import Lexicon
from src.forward_index import ForwardIndex
from src.inverted_index import InvertedIndex
from src.barrels import BarrelIndex, count_positions
from src.semantic import SemanticIndex


# File locations
PROCESSED_PATH = "data/processed/documents.jsonl"
SAMPLE_PATH = "data/sample/sample_documents.jsonl"

# Use the full processed dataset when it exists, otherwise the small sample
DATA_PATH = PROCESSED_PATH if os.path.exists(PROCESSED_PATH) else SAMPLE_PATH
MAX_DOCUMENTS = None
INDEX_PATH = "indexes"



# Maximum number of terms in each barrel
TERMS_PER_BARREL = 1000

# Maximum number of positions in each barrel (about 2 MB of JSON).
# Stops common words from making one barrel much bigger than the rest.
MAX_POSITIONS_PER_BARREL = 150000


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

    start_time = time.perf_counter()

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

    barrels = BarrelIndex(TERMS_PER_BARREL, MAX_POSITIONS_PER_BARREL)
    barrels.build(inverted_index)

    barrel_directory = os.path.join(INDEX_PATH, "barrels")
    barrels.save(barrel_directory)

    # Save lexicon for later use
    lexicon.save(os.path.join(INDEX_PATH, "lexicon.json"))

    print("Building semantic index...")
    semantic_index = SemanticIndex()
    semantic_index.build(tokenized_documents)
    semantic_index.save(os.path.join(INDEX_PATH, "semantic_index.npz"))

    # Size of every barrel, counted in positions
    barrel_sizes = [
        sum(count_positions(postings) for postings in barrel.values())
        for barrel in barrels.barrels.values()
    ]

    # Save basic facts about the index. The search side needs the
    # document count for IDF.
    index_info = {
        "total_docs": len(documents),
        "unique_terms": len(lexicon.term_to_id),
        "num_barrels": len(barrels.barrels),
        "terms_per_barrel": TERMS_PER_BARREL,
        "max_positions_per_barrel": MAX_POSITIONS_PER_BARREL
    }

    with open(
        os.path.join(INDEX_PATH, "index_info.json"),
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(index_info, file, indent=2)

    print("\nIndex building completed successfully!")
    print("Documents indexed:", len(documents))
    print("Unique terms:", len(lexicon.term_to_id))
    print("Number of barrels:", len(barrels.barrels))
    print("Largest barrel (positions):", max(barrel_sizes, default=0))
    print("Smallest barrel (positions):", min(barrel_sizes, default=0))
    print(f"Time taken: {time.perf_counter() - start_time:.1f} s")


if __name__ == "__main__":
    build_indexes()
