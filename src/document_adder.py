"""
Adds new documents to a running search engine without rebuilding the index.

The document is saved to the document store, then SearchEngine.add_document
indexes it in memory (searchable immediately, in well under a second) and
logs it to indexes/delta_documents.jsonl so it is still there after a
restart. Searches are never blocked while this happens. The next full
"python -m src.build_index" folds the added documents into the barrels.
"""

import threading

# Two uploads at once must not be given the same doc_id
_ADD_LOCK = threading.Lock()


class DocumentAdder:

    def __init__(self, engine, document_store, index_dir="indexes"):
        self.engine = engine
        self.document_store = document_store
        self.index_dir = index_dir

        self.lexicon = engine.lexicon

    def get_next_doc_id(self):
        known = []
        if self.document_store.offsets:
            known.append(max(self.document_store.offsets))
        max_doc_id = self.engine.info.get("max_doc_id")
        if max_doc_id is not None:
            known.append(max_doc_id)
        semantic = getattr(self.engine, "semantic_index", None)
        if semantic is not None and len(semantic.doc_ids):
            known.append(int(semantic.doc_ids.max()))
        return max(known, default=0) + 1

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

        with _ADD_LOCK:
            document = document.copy()
            document.pop("doc_id", None)
            document = {"doc_id": self.get_next_doc_id(), **document}

            # Store first: a document that is searchable must be retrievable
            self.document_store.add_document(document)

            return self.engine.add_document(document)
