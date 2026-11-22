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