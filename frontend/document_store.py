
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
