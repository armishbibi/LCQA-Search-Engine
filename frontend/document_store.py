
import json
import re


class DocumentStore:
    """
    Retrieves complete documents from the JSONL dataset
    without loading the entire dataset into memory.
    """

    def __init__(self, docs_path="data/processed/documents.jsonl"):
        self.docs_path = docs_path
        self.offsets = {}

        self._build_offset_index()

    def _build_offset_index(self):
        """Store the byte position of every document."""

        pattern = re.compile(rb'^\s*\{"doc_id"\s*:\s*(\d+)')

        with open(self.docs_path, "rb") as file:

            while True:
                position = file.tell()
                line = file.readline()

                if not line:
                    break

                match = pattern.match(line)

                if match:
                    doc_id = int(match.group(1))
                    self.offsets[doc_id] = position

        print(f"Document positions indexed: {len(self.offsets)}")

    def get_documents(self, doc_ids):
        """Retrieve complete documents using their IDs."""

        documents = []

        with open(self.docs_path, "rb") as file:

            for doc_id in doc_ids:

                position = self.offsets.get(doc_id)

                if position is None:
                    continue

                file.seek(position)
                line = file.readline()

                document = json.loads(line)
                documents.append(document)

        return documents

    
    def add_document(self, document):
        """
        Appends one document to the JSONL dataset and registers its offset.
        """

        required_fields = [
            "doc_id", "title", "content", "context", "metadata"
        ]

        # Validate document structure
        for field in required_fields:
            if field not in document:
                raise ValueError(f"Missing required field: {field}")

        doc_id = document["doc_id"]

        if not isinstance(doc_id, int) or isinstance(doc_id, bool):
            raise ValueError("doc_id must be an integer")

        if doc_id <= 0:
            raise ValueError("doc_id must be positive")

        if doc_id in self.offsets:
            raise ValueError(f"Document {doc_id} already exists")

        if not isinstance(document["metadata"], dict):
            raise ValueError("metadata must be a dictionary")

        # Convert the document to UTF-8 JSON
        line = json.dumps(
            document,
            ensure_ascii=False
        ).encode("utf-8") + b"\n"

        # Append without overwriting existing documents
        with open(self.docs_path, "a+b") as file:
            file.seek(0, 2)
            end_position = file.tell()

            # Ensure the previous document ends on its own line
            if end_position > 0:
                file.seek(-1, 2)
                if file.read(1) != b"\n":
                    file.seek(0, 2)
                    file.write(b"\n")

            new_offset = file.tell()
            file.write(line)

        # Register the new document's byte position
        self.offsets[doc_id] = new_offset

        return doc_id

