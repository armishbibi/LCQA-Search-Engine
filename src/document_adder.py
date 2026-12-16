
import json
import os

from src.tokenizer import tokenize_document
from src.forward_index import ForwardIndex


class DocumentAdder:

    def __init__(self, engine, document_store, index_dir="indexes"):
        self.engine = engine
        self.document_store = document_store
        self.index_dir = index_dir

        self.barrel_index = engine.barrel_index
        self.barrel_dir = engine.barrel_dir
        self.lexicon = engine.lexicon

        self.info_path = os.path.join(index_dir, "index_info.json")

    def get_next_doc_id(self):
        if not self.document_store.offsets:
            return 1
        return max(self.document_store.offsets) + 1

    def validate_document(self, document):
        required_fields = ["title", "content", "context", "metadata"]

        for field in required_fields:
            if field not in document:
                raise ValueError(f"Missing field: {field}")

        for field in ["title", "content", "context"]:
            if not isinstance(document[field], str) or not document[field].strip():
                raise ValueError(f"{field} must be non-empty text")

        if not isinstance(document["metadata"], dict):
            raise ValueError("metadata must be a dictionary")

        return True

    def add_document(self, document):
        self.validate_document(document)

        # Assign the next document ID.
        doc_id = self.get_next_doc_id()

        document = document.copy()
        document.pop("doc_id", None)
        document = {"doc_id": doc_id, **document}

        # Remember existing term IDs.
        old_term_ids = set(self.lexicon.term_to_id.values())

        # Tokenize the document.
        tokenized = tokenize_document(document)

        # Add terms to the lexicon.
        for field in ["title", "content", "context"]:
            self.lexicon.add_terms(tokenized[field])

        # Build this document's forward index.
        forward_index = ForwardIndex(self.lexicon)
        forward_index.add_document(tokenized)

        document_index = forward_index.get_document(doc_id)

        # Group postings by term ID.
        term_postings = {}

        for field_name, terms in document_index.items():
            for term_id, positions in terms.items():
                term_postings.setdefault(term_id, {})
                term_postings[term_id][field_name] = positions

        # Update affected barrels.
        for term_id, fields in term_postings.items():
            if term_id in old_term_ids:
                self.barrel_index.add_term_postings(
                    term_id, doc_id, fields, self.barrel_dir
                )
            else:
                self.barrel_index.add_new_term(
                    term_id, doc_id, fields, self.barrel_dir
                )

        # Save the updated lexicon.
        self.lexicon.save(os.path.join(self.index_dir, "lexicon.json"))

        # Append the document to the dataset.
        self.document_store.add_document(document)

        # Update index statistics.
        self.engine.info["total_docs"] += 1
        self.engine.info["unique_terms"] = len(self.lexicon.term_to_id)
        self.engine.info["num_barrels"] = len(self.barrel_index.barrel_starts)

        with open(self.info_path, "w", encoding="utf-8") as file:
            json.dump(self.engine.info, file, indent=4)

        # Update ranking statistics.
        self.engine.ranker.total_docs = self.engine.info["total_docs"]

        # Update semantic index if loaded.
        if getattr(self.engine, "semantic_index", None) is not None:
            self.engine.semantic_index.add_document(
                doc_id,
                tokenized.get("title", []),
                tokenized.get("content", []),
                tokenized.get("context", []),
            )
            self.engine.semantic_index.save(
                os.path.join(self.index_dir, "semantic_index.npz")
            )

        return {
            "doc_id": doc_id,
            "new_terms": len(self.lexicon.term_to_id) - len(old_term_ids),
            "total_terms": len(self.lexicon.term_to_id),
            "total_docs": self.engine.info["total_docs"],
            "total_barrels": self.engine.info["num_barrels"]
        }
