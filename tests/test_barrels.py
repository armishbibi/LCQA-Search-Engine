
import tempfile

from src.tokenizer import tokenize_document
from src.lexicon import Lexicon
from src.forward_index import ForwardIndex
from src.inverted_index import InvertedIndex
from src.barrels import BarrelIndex


documents = [
    {
        "doc_id": 1,
        "title": "What is Zakat?",
        "content": "Zakat is obligatory charity. Zakat is important.",
        "context": "Zakat is mentioned in Quran."
    },
    {
        "doc_id": 2,
        "title": "What is Salah?",
        "content": "Salah is an important prayer.",
        "context": "Salah is mentioned in Islam."
    }
]

# Step 1: Tokenize documents
tokenized_documents = [
    tokenize_document(doc) for doc in documents
]

# Step 2: Build Lexicon
lexicon = Lexicon()

for doc in tokenized_documents:
    for field in ["title", "content", "context"]:
        lexicon.add_terms(doc[field])

# Step 3: Build Forward Index
forward_index = ForwardIndex(lexicon)

for doc in tokenized_documents:
    forward_index.add_document(doc)

# Step 4: Build Inverted Index
inverted_index = InvertedIndex()
inverted_index.build(forward_index)

# Step 5: Build Barrels
barrels = BarrelIndex(terms_per_barrel=3)
barrels.build(inverted_index)

print("BARREL INFORMATION:")

for barrel_id, data in barrels.barrels.items():
    print(f"Barrel {barrel_id}: {list(data.keys())}")

# Step 6: Save and test loading from disk
with tempfile.TemporaryDirectory() as temp_dir:

    barrels.save(temp_dir)

    # Create a fresh object to simulate a new program session
    disk_barrels = BarrelIndex(terms_per_barrel=3)

    # Search for Zakat
    zakat_id = lexicon.get_term_id("zakat")

    results = disk_barrels.search(zakat_id, temp_dir)

    print("\nSEARCH RESULTS FOR ZAKAT:")
    print(results)

    assert 1 in results
    assert "title" in results[1]
    assert "content" in results[1]

    # Only one barrel should have been loaded
    assert len(disk_barrels.loaded_barrels) == 1

    print("\nBarrels loaded:", len(disk_barrels.loaded_barrels))

print("\nAll tests passed!")
