
from src.tokenizer import tokenize_document
from src.lexicon import Lexicon
from src.forward_index import ForwardIndex


# Sample documents
documents = [
    {
        "doc_id": 1,
        "title": "What is Zakat?",
        "content": "Zakat is obligatory charity. Zakat is important.",
        "context": "Zakat is mentioned in the Holy Quran."
    },
    {
        "doc_id": 2,
        "title": "What is Salah?",
        "content": "Salah is an important prayer.",
        "context": "Salah is one of the five pillars of Islam."
    }
]


# Step 1: Tokenize documents
tokenized_documents = []

for document in documents:
    tokenized = tokenize_document(document)
    tokenized_documents.append(tokenized)


# Step 2: Create Lexicon
lexicon = Lexicon()

# Add all tokens to Lexicon before indexing
for document in tokenized_documents:

    for field in ["title", "content", "context"]:
        lexicon.add_terms(document[field])


# Step 3: Create Forward Index
forward_index = ForwardIndex(lexicon)

# Add each document
for document in tokenized_documents:
    forward_index.add_document(document)


# Step 4: Display results
print("LEXICON:")
print(lexicon.term_to_id)

print("\nFORWARD INDEX:")
for doc_id, fields in forward_index.get_all().items():
    print(f"\nDocument {doc_id}:")
    for field, terms in fields.items():
        print(f"{field}: {terms}")


# Step 5: Test document lookup
print("\nLOOKUP DOCUMENT 1:")
print(forward_index.get_document(1))
