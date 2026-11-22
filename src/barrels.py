
import json
import os


class BarrelIndex:

    def __init__(self, terms_per_barrel=1000):
        if terms_per_barrel <= 0:
            raise ValueError("terms_per_barrel must be positive")

        self.terms_per_barrel = terms_per_barrel

        # All barrels currently held in memory
        self.barrels = {}

        # Barrels loaded from disk
        self.loaded_barrels = {}

    def get_barrel_id(self, term_id):
        """
        Calculates which barrel contains a term.
        """

        return term_id // self.terms_per_barrel

    def build(self, inverted_index):
        """
        Divides the Inverted Index into smaller barrels.
        """

        self.barrels = {}
        self.loaded_barrels = {}

        for term_id, postings in inverted_index.get_all().items():

            barrel_id = self.get_barrel_id(term_id)

            if barrel_id not in self.barrels:
                self.barrels[barrel_id] = {}

            self.barrels[barrel_id][term_id] = postings

    def save(self, directory="indexes/barrels"):
        """
        Saves every barrel as a separate JSON file.
        """

        os.makedirs(directory, exist_ok=True)

        for barrel_id, barrel_data in self.barrels.items():

            filepath = os.path.join(
                directory,
                f"barrel_{barrel_id}.json"
            )

            with open(filepath, "w", encoding="utf-8") as file:
                json.dump(barrel_data, file, ensure_ascii=False)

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

    def search(self, term_id, directory="indexes/barrels"):
        """
        Finds a term by loading only its required barrel.
        """

        barrel_id = self.get_barrel_id(term_id)

        # Check barrels already built in memory
        if barrel_id in self.barrels:
            return self.barrels[barrel_id].get(term_id, {})

        # Otherwise, load the required barrel from disk
        barrel = self.load_barrel(barrel_id, directory)

        return barrel.get(term_id, {})
