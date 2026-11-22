
from src.tokenizer import tokenize_text, tokenize_document


# Test 1: Basic tokenization
text = "What is Zakat in Islam?"

result = tokenize_text(text)

print("Test 1:", result)


# Test 2: Punctuation and capitalization
text = "ZAKAT, Charity! ISLAM?"

result = tokenize_text(text)

print("Test 2:", result)


# Test 3: Complete document
sample_document = {
    "doc_id": 1,
    "title": "What is Zakat?",
    "content": "Zakat is an obligatory form of charity.",
    "context": "Zakat is mentioned in the Holy Quran."
}

result = tokenize_document(sample_document)

print("\nTest 3: Complete document")
print(result)


# Test 4: Empty or invalid input
print("\nTest 4:", tokenize_text(None))
