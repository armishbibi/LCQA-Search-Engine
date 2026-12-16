import json


class Lexicon:

    def __init__(self):
        self.term_to_id = {}
        self.id_to_term = {}
        self.next_id = 0

    def add_term(self, term):

        if term in self.term_to_id:
            return self.term_to_id[term]

        term_id = self.next_id

        self.term_to_id[term] = term_id
        self.id_to_term[term_id] = term

        self.next_id += 1

        return term_id

    def get_term_id(self, term):
        return self.term_to_id.get(term)


    def get_term(self, term_id):
        return self.id_to_term.get(term_id)

    def add_terms(self, terms):

        term_ids = []

        for term in terms:
            term_id = self.add_term(term)
            term_ids.append(term_id)

        return term_ids

    def save(self, filepath):
        """
        Saves the Lexicon to a JSON file.
        """

        data = {
            "term_to_id": self.term_to_id,
            "id_to_term": self.id_to_term
        }

        # json.dumps uses the fast C encoder; json.dump to a file does not
        with open(filepath, "w", encoding="utf-8") as file:
            file.write(json.dumps(data, ensure_ascii=False))

    @classmethod
    def load(cls, filepath):
        """
        Loads a Lexicon saved by save() (or by build_index.py).
        """

        with open(filepath, "r", encoding="utf-8") as file:
            data = json.load(file)

        lexicon = cls()

        lexicon.term_to_id = data["term_to_id"]

        # Rebuild the reverse map from term_to_id. Its keys must be
        # integers, but JSON stores every key as a string.
        lexicon.id_to_term = {
            term_id: term for term, term_id in lexicon.term_to_id.items()
        }

        # New terms continue after the largest existing ID
        if lexicon.term_to_id:
            lexicon.next_id = max(lexicon.term_to_id.values()) + 1

        return lexicon