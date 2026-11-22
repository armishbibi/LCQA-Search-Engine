
class InvertedIndex:

    def __init__(self):
        self.index = {}

    def build(self, forward_index):
        """
        Builds the Inverted Index using the Forward Index.
        """

        self.index = {}

        # Go through every document
        for doc_id, fields in forward_index.get_all().items():

            # Go through title, content, and context
            for field_name, terms in fields.items():

                # Go through each term and its positions
                for term_id, positions in terms.items():

                    # Create an entry for a new term
                    if term_id not in self.index:
                        self.index[term_id] = {}

                    # Create an entry for a new document
                    if doc_id not in self.index[term_id]:
                        self.index[term_id][doc_id] = {}

                    # Store the field and its positions
                    self.index[term_id][doc_id][field_name] = positions.copy()

    def search(self, term_id):
        """
        Returns all documents containing a particular term.
        """

        return self.index.get(term_id, {})

    def get_all(self):
        """
        Returns the complete Inverted Index.
        """

        return self.index
