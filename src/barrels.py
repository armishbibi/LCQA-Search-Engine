"""
Barrels: the inverted index split into many small binary files.

Why binary and not JSON
-----------------------
With 66K documents (~100M word positions) a common word such as "the" has
postings in almost every document. As JSON its barrel is tens of MB and takes
seconds to parse into Python dicts, using hundreds of MB of RAM. Here every
barrel is a flat binary file that is memory-mapped (np.memmap): a query reads
only the bytes of the terms it needs, straight into NumPy arrays, in a few
milliseconds, and the operating system (not Python) holds the pages.

Files written into the barrel directory
---------------------------------------
    barrel_<id>.bin       one segment per term, terms in increasing ID order
    term_directory.npy    for every term ID: barrel, byte offset, df, positions
    barrel_ranges.json    first term ID of each barrel (+ settings)

Segment layout for one term (little-endian, start aligned to 8 bytes):
    doc_ids    uint32[df]        sorted increasing
    positions  uint32[npos]      per document: title, then content, then context
    tf         uint16[df, 3]     occurrences in title / content / context

The start of each document's positions is the running sum of tf, so it is
not stored.
"""

import json
import os
from bisect import bisect_right

import numpy as np

from src.postings import FIELDS, MAX_TF, TermPostings  # noqa: F401 (re-exported)


RANGES_FILE = "barrel_ranges.json"
DIRECTORY_FILE = "term_directory.npy"

DIRECTORY_DTYPE = np.dtype([
    ("barrel", "<i4"),     # -1 when the term has no postings
    ("offset", "<i8"),     # byte offset of the segment inside the barrel file
    ("df", "<u4"),         # number of documents
    ("npos", "<u8"),       # number of positions
])


def count_positions(postings):
    """
    Number of positions in a term's postings (doc_id -> field -> positions).
    Used as the "size" of a term when filling barrels.
    """

    total = 0

    for fields in postings.values():
        for positions in fields.values():
            total += len(positions)

    return total


def _barrel_path(directory, barrel_id):
    return os.path.join(directory, f"barrel_{barrel_id}.bin")


class BarrelWriter:
    """
    Writes barrels one term at a time, in increasing term ID order, so the
    full inverted index never has to be held in memory.

    A barrel is closed when it reaches terms_per_barrel terms or
    max_positions_per_barrel positions, whichever comes first. A single
    term bigger than the positions limit gets a barrel of its own.
    """

    def __init__(self, directory, terms_per_barrel=1000,
                 max_positions_per_barrel=150000):
        os.makedirs(directory, exist_ok=True)

        # Remove barrels from an older build (JSON or binary)
        for name in os.listdir(directory):
            if name.startswith("barrel_") and name.endswith((".json", ".bin")):
                os.remove(os.path.join(directory, name))

        self.directory = directory
        self.terms_per_barrel = terms_per_barrel
        self.max_positions_per_barrel = max_positions_per_barrel

        self.barrel_starts = []
        self.entries = {}          # term_id -> (barrel, offset, df, npos)
        self.max_term_id = -1

        self._file = None
        self._offset = 0
        self._terms_in_barrel = 0
        self._positions_in_barrel = 0
        self.barrel_sizes = []     # positions held by each barrel

    def start_barrel(self, term_id):
        """Closes the current barrel; the next term starts a new one."""
        if self._file is not None:
            self._file.close()
        barrel_id = len(self.barrel_starts)
        self.barrel_starts.append(term_id)
        self.barrel_sizes.append(0)
        self._file = open(_barrel_path(self.directory, barrel_id), "wb")
        self._offset = 0
        self._terms_in_barrel = 0
        self._positions_in_barrel = 0

    def add_term(self, term_id, doc_ids, tf, positions, auto_split=True):
        """
        Appends one term. auto_split=False keeps it in the current barrel
        (used when the caller has already decided the barrel boundaries).
        """
        if term_id <= self.max_term_id:
            raise ValueError("Terms must be written in increasing ID order")
        self.max_term_id = term_id

        doc_ids = np.ascontiguousarray(doc_ids, dtype="<u4")
        tf = np.ascontiguousarray(tf, dtype="<u2").reshape(-1, 3)
        positions = np.ascontiguousarray(positions, dtype="<u4")
        df = len(doc_ids)
        npos = len(positions)

        if df == 0:
            return

        barrel_is_full = self._file is None or (auto_split and (
            self._terms_in_barrel >= self.terms_per_barrel
            or (
                self.max_positions_per_barrel is not None
                and self._terms_in_barrel > 0
                and self._positions_in_barrel + npos > self.max_positions_per_barrel
            )
        ))
        if barrel_is_full:
            self.start_barrel(term_id)

        barrel_id = len(self.barrel_starts) - 1
        self.entries[term_id] = (barrel_id, self._offset, df, npos)

        data = doc_ids.tobytes() + positions.tobytes() + tf.tobytes()
        padding = (-len(data)) % 8
        self._file.write(data)
        if padding:
            self._file.write(b"\0" * padding)

        self._offset += len(data) + padding
        self._terms_in_barrel += 1
        self._positions_in_barrel += npos
        self.barrel_sizes[-1] += npos

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

        directory = np.zeros(self.max_term_id + 1, dtype=DIRECTORY_DTYPE)
        directory["barrel"] = -1
        for term_id, (barrel, offset, df, npos) in self.entries.items():
            directory[term_id] = (barrel, offset, df, npos)
        np.save(os.path.join(self.directory, DIRECTORY_FILE), directory)

        ranges = {
            "barrel_starts": self.barrel_starts,
            "terms_per_barrel": self.terms_per_barrel,
            "max_positions_per_barrel": self.max_positions_per_barrel,
        }
        with open(os.path.join(self.directory, RANGES_FILE), "w", encoding="utf-8") as file:
            json.dump(ranges, file)


class BarrelIndex:

    def __init__(self, terms_per_barrel=1000, max_positions_per_barrel=150000):
        """
        terms_per_barrel:         maximum number of terms in one barrel
        max_positions_per_barrel: maximum number of positions in one barrel
                                  (None means no limit)
        """

        if terms_per_barrel <= 0:
            raise ValueError("terms_per_barrel must be positive")

        if max_positions_per_barrel is not None and max_positions_per_barrel <= 0:
            raise ValueError("max_positions_per_barrel must be positive or None")

        self.terms_per_barrel = terms_per_barrel
        self.max_positions_per_barrel = max_positions_per_barrel

        # Barrels built in memory by build(): barrel_id -> term_id -> postings
        self.barrels = {}

        # Barrels opened from disk: barrel_id -> np.memmap of the file
        self.loaded_barrels = {}

        # First term ID of every barrel, in increasing order
        self.barrel_starts = []

        # Term directory read from disk (structured array indexed by term ID)
        self.directory = None

    # ------------------------------------------------------------------
    # Locating terms
    # ------------------------------------------------------------------

    def get_barrel_id(self, term_id):
        """
        Which barrel holds a term: binary search over the range starts,
        O(log number_of_barrels).
        """

        if not self.barrel_starts:
            return term_id // self.terms_per_barrel

        barrel_id = bisect_right(self.barrel_starts, term_id) - 1

        return max(barrel_id, 0)

    def document_frequency(self, term_id):
        """Documents containing the term in the saved barrels (0 if none)."""
        if self.directory is None or not 0 <= term_id < len(self.directory):
            return 0
        return int(self.directory[term_id]["df"])

    # ------------------------------------------------------------------
    # Building (small, in-memory inverted indexes)
    # ------------------------------------------------------------------

    def build(self, inverted_index):
        """
        Divides an in-memory InvertedIndex into barrels. Terms are visited in
        increasing term ID order; a barrel is closed when it reaches either
        limit. build_index.py streams large collections through BarrelWriter
        instead, so this is used for small indexes.
        """

        self.barrels = {}
        self.loaded_barrels = {}
        self.barrel_starts = []

        all_postings = inverted_index.get_all()

        barrel_id = -1
        terms_in_barrel = 0
        positions_in_barrel = 0

        for term_id in sorted(all_postings):

            postings = all_postings[term_id]
            term_size = count_positions(postings)

            barrel_is_full = (
                barrel_id == -1
                or terms_in_barrel >= self.terms_per_barrel
                or (
                    self.max_positions_per_barrel is not None
                    and positions_in_barrel + term_size > self.max_positions_per_barrel
                )
            )

            if barrel_is_full:
                barrel_id += 1
                self.barrels[barrel_id] = {}
                self.barrel_starts.append(term_id)
                terms_in_barrel = 0
                positions_in_barrel = 0

            self.barrels[barrel_id][term_id] = postings
            terms_in_barrel += 1
            positions_in_barrel += term_size

    def save(self, directory="indexes/barrels"):
        """
        Saves the barrels built by build() as binary files, keeping the same
        barrel boundaries.
        """

        writer = BarrelWriter(directory, self.terms_per_barrel,
                              self.max_positions_per_barrel)

        for barrel_id in sorted(self.barrels):
            writer.start_barrel(self.barrel_starts[barrel_id])
            for term_id in sorted(self.barrels[barrel_id]):
                arrays = TermPostings.from_dict(self.barrels[barrel_id][term_id])
                writer.add_term(term_id, arrays.doc_ids, arrays.tf,
                                arrays.positions, auto_split=False)

        writer.close()

    # ------------------------------------------------------------------
    # Reading from disk
    # ------------------------------------------------------------------

    def load_ranges(self, directory="indexes/barrels"):
        """
        Loads the barrel ranges and the term directory saved on disk.
        """

        if self.barrel_starts and self.directory is not None:
            return True

        filepath = os.path.join(directory, RANGES_FILE)

        if not os.path.exists(filepath):
            return False

        with open(filepath, "r", encoding="utf-8") as file:
            ranges = json.load(file)

        if not self.barrel_starts:
            self.barrel_starts = ranges["barrel_starts"]
            self.terms_per_barrel = ranges.get("terms_per_barrel", self.terms_per_barrel)
            self.max_positions_per_barrel = ranges.get(
                "max_positions_per_barrel", self.max_positions_per_barrel
            )

        directory_path = os.path.join(directory, DIRECTORY_FILE)
        if os.path.exists(directory_path):
            self.directory = np.load(directory_path)

        return True

    def load_barrel(self, barrel_id, directory="indexes/barrels"):
        """
        Opens one barrel file (memory-mapped; nothing is read until used).
        """

        if barrel_id in self.loaded_barrels:
            return self.loaded_barrels[barrel_id]

        path = _barrel_path(directory, barrel_id)

        if not os.path.exists(path):
            raise FileNotFoundError(path)

        if os.path.getsize(path) == 0:
            data = np.zeros(0, dtype=np.uint8)
        else:
            data = np.memmap(path, dtype=np.uint8, mode="r")

        self.loaded_barrels[barrel_id] = data

        return data

    def get_term_postings(self, term_id, directory="indexes/barrels"):
        """
        A term's postings as TermPostings arrays, or None if it has none.
        Only the term's own barrel is opened.
        """

        # Barrels built in memory (not yet saved)
        if self.barrels:
            barrel = self.barrels.get(self.get_barrel_id(term_id), {})
            postings = barrel.get(term_id)
            return TermPostings.from_dict(postings) if postings else None

        self.load_ranges(directory)

        if self.directory is None or not 0 <= term_id < len(self.directory):
            return None

        barrel_id, offset, df, npos = self.directory[term_id].tolist()

        if barrel_id < 0 or df == 0:
            return None

        data = self.load_barrel(barrel_id, directory)

        start = offset
        doc_ids = data[start:start + 4 * df].view("<u4")
        start += 4 * df
        positions = data[start:start + 4 * npos].view("<u4")
        start += 4 * npos
        tf = data[start:start + 6 * df].view("<u2").reshape(df, 3)

        return TermPostings(doc_ids=doc_ids, tf=tf, positions=positions)

    def search(self, term_id, directory="indexes/barrels"):
        """
        A term's postings as doc_id -> field_name -> positions.
        """

        postings = self.get_term_postings(term_id, directory)

        return postings.to_dict() if postings is not None else {}

    def close(self):
        """Releases memory-mapped barrel files."""
        self.loaded_barrels.clear()
