
import json
import os
import shutil
import sys

sys.path.insert(0, os.getcwd())

from src.lexicon import Lexicon
from src.forward_index import ForwardIndex
from src.inverted_index import InvertedIndex
from src.barrels import BarrelIndex
from src.engine import SearchEngine
from src.document_adder import DocumentAdder
from frontend.document_store import DocumentStore


WORK_DIR = "test_incremental/run_data"
INDEX_DIR = os.path.join(WORK_DIR, "indexes")
BARREL_DIR = os.path.join(INDEX_DIR, "barrels")
DOCS_PATH = os.path.join(WORK_DIR, "documents.jsonl")

# Start with a clean test environment.
if os.path.exists(WORK_DIR):
    shutil.rmtree(WORK_DIR)

os.makedirs(BARREL_DIR, exist_ok=True)

# Create one initial document.
seed = {
    "doc_id": 1,
    "title": "Prayer guide",
    "content": "Learn about daily prayer",
    "context": "A simple guide",
    "metadata": {"answer_length": 5, "context_length": 3}
}

with open(DOCS_PATH, "w", encoding="utf-8") as file:
    file.write(json.dumps(seed, ensure_ascii=False) + "\n")

# Build a tiny initial index.
lexicon = Lexicon()
forward = ForwardIndex(lexicon)

from src.tokenizer import tokenize_document

tokens = tokenize_document(seed)

for field in ["title", "content", "context"]:
    lexicon.add_terms(tokens[field])

forward.add_document(tokens)

inverted = InvertedIndex()
inverted.build(forward)

barrels = BarrelIndex(
    terms_per_barrel=2,
    max_positions_per_barrel=100
)
barrels.build(inverted)
barrels.save(BARREL_DIR)
lexicon.save(os.path.join(INDEX_DIR, "lexicon.json"))

info = {
    "total_docs": 1,
    "unique_terms": len(lexicon.term_to_id),
    "num_barrels": len(barrels.barrel_starts),
    "terms_per_barrel": 2,
    "max_positions_per_barrel": 100
}

with open(os.path.join(INDEX_DIR, "index_info.json"), "w") as file:
    json.dump(info, file, indent=4)

# Load the engine and add a second document.
engine = SearchEngine(INDEX_DIR)
store = DocumentStore(DOCS_PATH)
adder = DocumentAdder(engine, store, INDEX_DIR)

new_document = {
    "title": "Zakat guide",
    "content": "Prayer and zakat are important",
    "context": "New searchable phrase",
    "metadata": {"answer_length": 5, "context_length": 3}
}

result = adder.add_document(new_document)

# Search using an existing term and a newly introduced term.
existing_search = engine.search("prayer")
new_search = engine.search("zakat")

existing_ids = {doc_id for doc_id, score in existing_search["results"]}
new_ids = {doc_id for doc_id, score in new_search["results"]}

retrieved = store.get_documents([2])

assert 2 in existing_ids, "New document missing from existing-term search"
assert new_ids == {2}, "New-term search returned incorrect results"
assert len(retrieved) == 1, "DocumentStore could not retrieve new document"
assert retrieved[0]["title"] == "Zakat guide"
assert engine.info["total_docs"] == 2
# Verify that the saved index works after restarting the engine.
restarted_engine = SearchEngine(INDEX_DIR)
restarted_store = DocumentStore(DOCS_PATH)

restarted_search = restarted_engine.search("zakat")
restarted_ids = {
    doc_id for doc_id, score in restarted_search["results"]
}

assert 2 in restarted_ids, "Document missing after engine restart"
assert restarted_engine.info["total_docs"] == 2
assert restarted_store.get_documents([2])[0]["title"] == "Zakat guide"

print("Restart persistence: PASSED")
print("\nALL TESTS PASSED")
print("Added document:", result["doc_id"])
print("New terms:", result["new_terms"])
print("Existing-term search IDs:", sorted(existing_ids))
print("New-term search IDs:", sorted(new_ids))
print("Retrieved title:", retrieved[0]["title"])
print("Updated document count:", engine.info["total_docs"])
print("Updated barrel count:", result["total_barrels"])
