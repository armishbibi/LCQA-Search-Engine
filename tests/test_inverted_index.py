
from src.tokenizer import tokenize_document
from src.lexicon import Lexicon
from src.forward_index import ForwardIndex
from src.inverted_index import InvertedIndex


documents = [
    {
        "doc_id": 1,
        "title": "What is Zakat?",
        "content": "Zakat is charity. Zakat is important.",
        "context": "Zakat is mentioned in Quran."
    },
    {
        "doc_id": 2,
        "title": "What is Salah?",
        "content": "Salah is prayer.",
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

# Step 5: Display Inverted Index
print("INVERTED INDEX:")

for term_id, postings in inverted_index.get_all().items():
    term = lexicon.get_term(term_id)
    print(f"\n{term} (ID: {term_id}):")

    for doc_id, fields in postings.items():
        print(f"Document {doc_id}: {fields}")

# Step 6: Search for Zakat
zakat_id = lexicon.get_term_id("zakat")

print("\nSEARCH RESULTS FOR ZAKAT:")
print(inverted_index.search(zakat_id))

# Verification
assert 1 in inverted_index.search(zakat_id)
assert 2 not in inverted_index.search(zakat_id)

print("\nAll tests passed!")
