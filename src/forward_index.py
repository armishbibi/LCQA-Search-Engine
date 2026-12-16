import os

import numpy as np

FORWARD_FILE = "forward_index.bin"
FORWARD_DIRECTORY_FILE = "forward_directory.npy"

FORWARD_DIRECTORY_DTYPE = np.dtype([
    ("doc_id", "<u4"),
    ("offset", "<i8"),
    ("nterms", "<u4"),
])


FIELDS = ("title", "content", "context")


def document_term_fields(lexicon, tokenized_document):
    """
    One document's postings: term_id -> field_name -> positions.
    Every token must already be in the lexicon.
    """
    term_fields = {}
    get_id = lexicon.term_to_id.get

    for name in FIELDS:
        for position, token in enumerate(tokenized_document.get(name, [])):
            term_id = get_id(token)
            if term_id is None:
                continue
            fields = term_fields.get(term_id)
            if fields is None:
                fields = term_fields[term_id] = {}
            positions = fields.get(name)
            if positions is None:
                fields[name] = [position]
            else:
                positions.append(position)

    return term_fields


class ForwardIndexWriter:
    """
    Saves the forward index one document at a time (no full copy in RAM).

    forward_index.bin, per document (start aligned to 8 bytes):
        term_ids  uint32[n]      the document's distinct terms
        tf        uint16[n, 3]   occurrences in title / content / context
    forward_directory.npy: doc_id, byte offset and n for every document.
    """

    def __init__(self, index_dir):
        os.makedirs(index_dir, exist_ok=True)
        self.index_dir = index_dir
        self._file = open(os.path.join(index_dir, FORWARD_FILE), "wb")
        self._offset = 0
        self._rows = []

    def add(self, doc_id, term_ids, tf):
        term_ids = np.ascontiguousarray(term_ids, dtype="<u4")
        tf = np.ascontiguousarray(tf, dtype="<u2").reshape(-1, 3)
        data = term_ids.tobytes() + tf.tobytes()
        padding = (-len(data)) % 8
        self._file.write(data + b"\0" * padding)
        self._rows.append((doc_id, self._offset, len(term_ids)))
        self._offset += len(data) + padding

    def close(self):
        self._file.close()
        directory = np.array(self._rows, dtype=FORWARD_DIRECTORY_DTYPE)
        np.save(os.path.join(self.index_dir, FORWARD_DIRECTORY_FILE), directory)


class ForwardIndexReader:
    """Reads documents saved by ForwardIndexWriter (memory-mapped)."""

    def __init__(self, index_dir):
        self.directory = np.load(os.path.join(index_dir, FORWARD_DIRECTORY_FILE))
        path = os.path.join(index_dir, FORWARD_FILE)
        if os.path.getsize(path):
            self._data = np.memmap(path, dtype=np.uint8, mode="r")
        else:
            self._data = np.zeros(0, dtype=np.uint8)
        self.doc_ids = self.directory["doc_id"]
        self._row_of = None

    def __len__(self):
        return len(self.directory)

    def read_row(self, row):
        """(term_ids uint32[n], tf uint16[n, 3]) of the row-th document."""
        _, offset, n = self.directory[row].tolist()
        term_ids = self._data[offset:offset + 4 * n].view("<u4")
        tf = self._data[offset + 4 * n:offset + 10 * n].view("<u2").reshape(n, 3)
        return term_ids, tf

    def get_document(self, doc_id):
        """term_id -> [tf_title, tf_content, tf_context], or None."""
        if self._row_of is None:
            self._row_of = {int(d): r for r, d in enumerate(self.doc_ids)}
        row = self._row_of.get(int(doc_id))
        if row is None:
            return None
        term_ids, tf = self.read_row(row)
        return {int(t): f.tolist() for t, f in zip(term_ids, tf)}

    def close(self):
        self._data = None


class ForwardIndex:

    def __init__(self, lexicon):
        # Store the Lexicon object
        self.lexicon = lexicon

        # Main Forward Index
        self.index = {}

    def process_field(self, tokens):
        """
        Converts tokens into:
        term_id -> list of positions
        """

        field_index = {}

        for position, token in enumerate(tokens):

            # Get the token's ID from Lexicon
            term_id = self.lexicon.get_term_id(token)

            # Skip terms not found in Lexicon
            if term_id is None:
                continue

            # Create an entry if the term is new
            if term_id not in field_index:
                field_index[term_id] = []

            # Store the position
            field_index[term_id].append(position)

        return field_index

    def add_document(self, tokenized_document):
        """
        Adds one complete document to the Forward Index.
        """

        doc_id = tokenized_document["doc_id"]

        # Prevent accidental overwriting
        if doc_id in self.index:
            raise ValueError(f"Document {doc_id} already exists")

        self.index[doc_id] = {
            "title": self.process_field(
                tokenized_document.get("title", [])
            ),

            "content": self.process_field(
                tokenized_document.get("content", [])
            ),

            "context": self.process_field(
                tokenized_document.get("context", [])
            )
        }

    def get_document(self, doc_id):
        """
        Returns the Forward Index entry for a document.
        """

        return self.index.get(doc_id)

    def get_all(self):
        """
        Returns the complete Forward Index.
        """

        return self.index
