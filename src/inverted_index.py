
class InvertedIndex:

    def __init__(self):
        self.index = {}

    def build(self, forward_index):
        """
        Builds the Inverted Index using the Forward Index.
        """

        self.index = {}

        for doc_id, fields in forward_index.get_all().items():

            for field_name, terms in fields.items():

                for term_id, positions in terms.items():

                    if term_id not in self.index:
                        self.index[term_id] = {}

                    if doc_id not in self.index[term_id]:
                        self.index[term_id][doc_id] = {}

                    self.index[term_id][doc_id][field_name] = positions.copy()

    def add_document(self, forward_index, doc_id):
        """
        Adds one document's postings without rebuilding the index.
        """

        document = forward_index.get_all().get(doc_id)

        if document is None:
            raise ValueError(f"Document {doc_id} not found in forward index")

        for field_name, terms in document.items():

            for term_id, positions in terms.items():

                self.index.setdefault(term_id, {})
                self.index[term_id].setdefault(doc_id, {})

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
