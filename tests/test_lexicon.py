
from src.lexicon import Lexicon

# Create a Lexicon object
lexicon = Lexicon()

# First document tokens
document1 = ["what", "is", "zakat", "in", "islam"]

# Second document tokens
document2 = ["zakat", "is", "an", "obligatory", "charity"]

# Add first document
ids1 = lexicon.add_terms(document1)

# Add second document
ids2 = lexicon.add_terms(document2)

print("Document 1 IDs:", ids1)
print("Document 2 IDs:", ids2)

print("\nTerm to ID:")
print(lexicon.term_to_id)

print("\nID to Term:")
print(lexicon.id_to_term)

# Test lookups
print("\nID of zakat:", lexicon.get_term_id("zakat"))
print("Term with ID 3:", lexicon.get_term(3))

# Check duplicate handling
print("\nAdding zakat again:")
print(lexicon.add_term("zakat"))

# Total unique terms
print("\nTotal unique terms:", lexicon.next_id)
