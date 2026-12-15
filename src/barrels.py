
import json
import os
from bisect import bisect_right


# File that records where each barrel's term ID range starts
RANGES_FILE = "barrel_ranges.json"


def count_positions(postings):
    """
    Counts how many positions a term's postings hold.

    postings: doc_id -> field_name -> list of positions

    This is used as the "size" of a term: the more positions,
    the bigger the term's entry in the barrel file.
    """

    total = 0

    for fields in postings.values():
        for positions in fields.values():
            total += len(positions)

    return total


class BarrelIndex:

    def __init__(self, terms_per_barrel=1000, max_positions_per_barrel=150000):
        """
        A barrel holds a range of term IDs. A barrel is closed and a new one
        started when it reaches either limit, whichever comes first:

        terms_per_barrel:         maximum number of terms in one barrel
        max_positions_per_barrel: maximum number of positions in one barrel
                                  ( helps keep barrel files reasonably sized). None means no limit.

        Term IDs are given in first-seen order, so very common words
        ("the", "of", "and") have small IDs. With a fixed number of terms per
        barrel they would all fall into barrel 0, making it huge. The
        positions limit closes a barrel early when it fills up, so every
        barrel ends up roughly the same size.
        """

        if terms_per_barrel <= 0:
            raise ValueError("terms_per_barrel must be positive")

        if max_positions_per_barrel is not None and max_positions_per_barrel <= 0:
            raise ValueError("max_positions_per_barrel must be positive or None")

        self.terms_per_barrel = terms_per_barrel
        self.max_positions_per_barrel = max_positions_per_barrel

        # All barrels currently held in memory
        self.barrels = {}

        # Barrels loaded from disk
        self.loaded_barrels = {}

        # First term ID of every barrel, in increasing order.
        # barrel_starts[i] is the smallest term ID stored in barrel i.
        self.barrel_starts = []

    def get_barrel_id(self, term_id):
        """
        Calculates which barrel contains a term.

        Barrels hold consecutive ranges of term IDs, so binary search over
        the range starts finds the barrel in O(log number_of_barrels).
        """

        # No ranges known (old index without a ranges file):
        # fall back to fixed-size ranges
        if not self.barrel_starts:
            return term_id // self.terms_per_barrel

        # Index of the last range start that is <= term_id
        barrel_id = bisect_right(self.barrel_starts, term_id) - 1

        return max(barrel_id, 0)

    def build(self, inverted_index):
        """
        Divides the Inverted Index into smaller barrels.

        Terms are visited in increasing term ID order and added to the
        current barrel until it is full. A single term that is bigger than
        the positions limit gets a barrel of its own.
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

            # Decide whether the current barrel can take this term
            barrel_is_full = (
                barrel_id == -1
                or terms_in_barrel >= self.terms_per_barrel
                or (
                    self.max_positions_per_barrel is not None
                    and positions_in_barrel + term_size > self.max_positions_per_barrel
                )
            )

            # Start a new barrel beginning at this term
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
        Saves every barrel as a separate JSON file, plus the barrel ranges.
        """

        os.makedirs(directory, exist_ok=True)

        for barrel_id, barrel_data in self.barrels.items():

            filepath = os.path.join(
                directory,
                f"barrel_{barrel_id}.json"
            )

            with open(filepath, "w", encoding="utf-8") as file:
                json.dump(barrel_data, file, ensure_ascii=False)

        # Save where each barrel's range starts, so a new program session
        # can find the right barrel for any term
        ranges = {
            "barrel_starts": self.barrel_starts,
            "terms_per_barrel": self.terms_per_barrel,
            "max_positions_per_barrel": self.max_positions_per_barrel
        }

        with open(os.path.join(directory, RANGES_FILE), "w", encoding="utf-8") as file:
            json.dump(ranges, file)

    def load_ranges(self, directory="indexes/barrels"):
        """
        Loads the barrel ranges and settings saved by save().
        """

        if self.barrel_starts:
            return True

        filepath = os.path.join(directory, RANGES_FILE)

        if not os.path.exists(filepath):
            return False

        with open(filepath, "r", encoding="utf-8") as file:
            ranges = json.load(file)

        self.barrel_starts = ranges["barrel_starts"]

        self.terms_per_barrel = ranges.get(
            "terms_per_barrel",
            self.terms_per_barrel
        )

        self.max_positions_per_barrel = ranges.get(
            "max_positions_per_barrel",
            self.max_positions_per_barrel
        )

        return True

    def load_barrel(self, barrel_id, directory="indexes/barrels"):
        """
        Loads one barrel from disk.
        """

        if barrel_id in self.loaded_barrels:
            return self.loaded_barrels[barrel_id]

        filepath = os.path.join(
            directory,
            f"barrel_{barrel_id}.json"
        )

        with open(filepath, "r", encoding="utf-8") as file:
            data = json.load(file)

        # JSON converts dictionary keys into strings.
        # Convert term IDs and document IDs back to integers.
        restored_data = {}

        for term_id, documents in data.items():

            restored_data[int(term_id)] = {}

            for doc_id, fields in documents.items():

                restored_data[int(term_id)][int(doc_id)] = fields

        self.loaded_barrels[barrel_id] = restored_data

        return restored_data

    def add_term_postings(self, term_id, doc_id, fields, directory="indexes/barrels"):
        """
        Adds one document's postings for a term to its existing barrel.
        """

        os.makedirs(directory, exist_ok=True)

        # Find the barrel assigned to this term
        self.load_ranges(directory)
        barrel_id = self.get_barrel_id(term_id)

        # Get the existing barrel, either from memory or disk
        if barrel_id in self.barrels:
            barrel = self.barrels[barrel_id]

        elif barrel_id in self.loaded_barrels:
            barrel = self.loaded_barrels[barrel_id]

        else:
            barrel = self.load_barrel(barrel_id, directory)

        # Add this document's postings
        barrel.setdefault(term_id, {})

        if doc_id in barrel[term_id]:
            raise ValueError(
                f"Document {doc_id} already exists for term {term_id}"
            )

        barrel[term_id][doc_id] = fields.copy()

        # Persist only the affected barrel
        filepath = os.path.join(directory, f"barrel_{barrel_id}.json")

        with open(filepath, "w", encoding="utf-8") as file:
            json.dump(barrel, file, ensure_ascii=False)

        # Keep the cached data synchronized
        self.loaded_barrels[barrel_id] = barrel

        return barrel_id

    def add_new_term(self, term_id, doc_id, fields, directory="indexes/barrels"):
        """
        Adds a completely new term to the last barrel.
        Creates another barrel if the current one is full.
        """

        os.makedirs(directory, exist_ok=True)
        self.load_ranges(directory)

        # New term IDs must be greater than every existing term ID.
        if self.barrel_starts and term_id <= max(self.barrel_starts):
            raise ValueError("New term ID must be greater than existing term IDs")

        # Find the last barrel.
        if not self.barrel_starts:
            barrel_id = 0
            self.barrel_starts.append(term_id)
            self.barrels[barrel_id] = {}
        else:
            barrel_id = len(self.barrel_starts) - 1

            if barrel_id in self.barrels:
                barrel = self.barrels[barrel_id]
            elif barrel_id in self.loaded_barrels:
                barrel = self.loaded_barrels[barrel_id]
            else:
                barrel = self.load_barrel(barrel_id, directory)

            positions_used = sum(
                count_positions({tid: postings})
                for tid, postings in barrel.items()
            )

            new_positions = sum(len(pos) for pos in fields.values())

            barrel_is_full = (
                len(barrel) >= self.terms_per_barrel
                or (
                    self.max_positions_per_barrel is not None
                    and positions_used + new_positions > self.max_positions_per_barrel
                )
            )

            if barrel_is_full:
                barrel_id += 1
                self.barrel_starts.append(term_id)
                barrel = {}
            else:
                barrel[term_id] = {doc_id: fields.copy()}

            self.barrels[barrel_id] = barrel

        if term_id not in self.barrels[barrel_id]:
            self.barrels[barrel_id][term_id] = {doc_id: fields.copy()}

        # Save the updated barrel.
        filepath = os.path.join(directory, f"barrel_{barrel_id}.json")

        with open(filepath, "w", encoding="utf-8") as file:
            json.dump(self.barrels[barrel_id], file, ensure_ascii=False)

        # Update range metadata.
        ranges = {
            "barrel_starts": self.barrel_starts,
            "terms_per_barrel": self.terms_per_barrel,
            "max_positions_per_barrel": self.max_positions_per_barrel
        }

        with open(os.path.join(directory, RANGES_FILE), "w", encoding="utf-8") as file:
            json.dump(ranges, file)

        self.loaded_barrels[barrel_id] = self.barrels[barrel_id]

        return barrel_id
    def search(self, term_id, directory="indexes/barrels"):
        """
        Finds a term by loading only its required barrel.
        """

        # A fresh object needs the saved ranges to find the right barrel
        if not self.barrels:
            self.load_ranges(directory)

        barrel_id = self.get_barrel_id(term_id)

        # Check barrels already built in memory
        if barrel_id in self.barrels:
            return self.barrels[barrel_id].get(term_id, {})

        # Otherwise, load the required barrel from disk
        barrel = self.load_barrel(barrel_id, directory)

        return barrel.get(term_id, {})
