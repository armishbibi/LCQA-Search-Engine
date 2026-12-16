"""
A term's postings as NumPy arrays.

Shared by the barrels (storage), the searcher and the ranker, so that a
query never has to turn postings into Python dicts and lists.

    doc_ids    uint32[df]        documents containing the term, sorted
    tf         uint16[df, 3]     occurrences in title / content / context
    positions  uint32[npos]      per document: title, then content, then context
"""

from dataclasses import dataclass

import numpy as np

FIELDS = ("title", "content", "context")

# Largest term frequency a field can store (uint16)
MAX_TF = np.iinfo(np.uint16).max


@dataclass
class TermPostings:
    """
    One term's postings as NumPy arrays (views into a memory-mapped barrel).
    """

    doc_ids: np.ndarray      # uint32[df]
    tf: np.ndarray           # uint16[df, 3]
    positions: np.ndarray    # uint32[npos]

    _offsets: np.ndarray = None

    @property
    def df(self):
        return len(self.doc_ids)

    def offsets(self):
        """Start of every (document, field) run inside `positions`."""
        if self._offsets is None:
            flat = self.tf.reshape(-1).astype(np.int64)
            self._offsets = np.concatenate(([0], np.cumsum(flat)))
        return self._offsets

    def field_positions(self, row, field_idx):
        offsets = self.offsets()
        start = offsets[row * 3 + field_idx]
        return self.positions[start:offsets[row * 3 + field_idx + 1]]

    def to_dict(self):
        """doc_id -> field_name -> [positions], fields with no hits left out."""
        result = {}
        offsets = self.offsets()
        positions = self.positions

        for row, doc_id in enumerate(self.doc_ids.tolist()):
            fields = {}
            for f_idx, name in enumerate(FIELDS):
                start = offsets[row * 3 + f_idx]
                end = offsets[row * 3 + f_idx + 1]
                if end > start:
                    fields[name] = positions[start:end].tolist()
            result[doc_id] = fields

        return result

    @classmethod
    def from_dict(cls, postings):
        """Builds arrays from doc_id -> field_name -> positions."""
        doc_ids = sorted(postings)
        tf = np.zeros((len(doc_ids), 3), dtype=np.uint16)
        chunks = []

        for row, doc_id in enumerate(doc_ids):
            fields = postings[doc_id]
            for f_idx, name in enumerate(FIELDS):
                pos = list(fields.get(name, ()))[:MAX_TF]
                tf[row, f_idx] = len(pos)
                chunks.extend(pos)

        return cls(
            doc_ids=np.asarray(doc_ids, dtype=np.uint32),
            tf=tf,
            positions=np.asarray(chunks, dtype=np.uint32),
        )

    @classmethod
    def concat(cls, parts):
        """Joins postings whose doc IDs are increasing from part to part."""
        parts = [p for p in parts if p is not None and p.df]
        if not parts:
            return None
        if len(parts) == 1:
            return parts[0]
        return cls(
            doc_ids=np.concatenate([p.doc_ids for p in parts]),
            tf=np.concatenate([p.tf for p in parts]),
            positions=np.concatenate([p.positions for p in parts]),
        )
